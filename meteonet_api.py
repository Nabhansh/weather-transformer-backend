from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator, model_validator

from app.inference.meteonet_model import (
    SpatiotemporalFusionTransformer,
)


# ================================================================
# PATHS
# ================================================================

ROOT = Path(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

MODEL_DIR = ROOT / "models"

CHECKPOINT_PATH = (
    MODEL_DIR /
    "spatiotemporal_fusion_best.pt"
)

STATS_PATH = (
    MODEL_DIR /
    "meteonet_normalization_stats.npz"
)

TRAINING_INPUT_CONTRACT_PATH = (
    MODEL_DIR /
    "meteonet_training_input_contract.json"
)

SATELLITE_CHANNELS = ["IR039", "IR108", "WV062", "VIS06"]
AROME_CHANNELS = ["ws", "p3031", "u10", "v10"]


# ================================================================
# DEVICE
# ================================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ================================================================
# LOAD NORMALIZATION
# ================================================================

if not STATS_PATH.is_file():
    raise FileNotFoundError(
        f"Normalization file not found: {STATS_PATH}"
    )

stats = np.load(
    STATS_PATH,
    allow_pickle=False,
)

SAT_MEAN = stats["sat_mean"].astype(
    np.float32
)

SAT_STD = stats["sat_std"].astype(
    np.float32
)

AROME_MEAN = stats["arome_mean"].astype(
    np.float32
)

AROME_STD = stats["arome_std"].astype(
    np.float32
)

stats.close()


if SAT_MEAN.shape != (4,):
    raise RuntimeError(
        f"Invalid satellite mean shape: "
        f"{SAT_MEAN.shape}"
    )

if SAT_STD.shape != (4,):
    raise RuntimeError(
        f"Invalid satellite std shape: "
        f"{SAT_STD.shape}"
    )

if AROME_MEAN.shape != (4,):
    raise RuntimeError(
        f"Invalid AROME mean shape: "
        f"{AROME_MEAN.shape}"
    )

if AROME_STD.shape != (4,):
    raise RuntimeError(
        f"Invalid AROME std shape: "
        f"{AROME_STD.shape}"
    )


# ================================================================
# LOAD MODEL
# ================================================================

if not CHECKPOINT_PATH.is_file():
    raise FileNotFoundError(
        f"Checkpoint not found: {CHECKPOINT_PATH}"
    )


model = SpatiotemporalFusionTransformer(
    satellite_channels=4,
    arome_channels=4,
    hidden=64,
    temporal_heads=4,
    temporal_layers=2,
    temporal_ff=128,
    dropout=0.10,
).to(DEVICE)


checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False,
)


model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True,
)

model.eval()


def count_parameters(
    module: torch.nn.Module,
) -> int:

    return sum(
        parameter.numel()
        for parameter in module.parameters()
    )


PARAMETERS = count_parameters(model)

if PARAMETERS != 605_889:
    raise RuntimeError(
        f"Unexpected parameter count: "
        f"{PARAMETERS}"
    )


CHECKPOINT_EPOCH = int(
    checkpoint["epoch"]
)

VALIDATION_MAE = float(
    checkpoint["val_mae_c"]
)

VALIDATION_RMSE = float(
    checkpoint["val_rmse_c"]
)

RESIDUAL_MEAN = float(
    checkpoint["residual_mean"]
)

RESIDUAL_STD = float(
    checkpoint["residual_std"]
)


# ================================================================
# REQUEST SCHEMA
# ================================================================

class ForecastRequest(BaseModel):

    satellite: List[
        List[
            List[
                List[float]
            ]
        ]
    ] = Field(
        ...,
        description=(
            "Shape: "
            "(3, 4, 41, 41). "
            "Channels: IR039, IR108, WV062, VIS06."
        ),
    )

    arome: List[
        List[
            List[
                List[float]
            ]
        ]
    ] = Field(
        ...,
        description=(
            "Shape: "
            "(3, 4, 41, 41). "
            "Channels: ws, p3031, u10, v10."
        ),
    )

    input_valid_times: List[datetime] = Field(
        ...,
        description=(
            "Three timezone-aware UTC timestamps, one hour apart, "
            "ordered oldest to newest."
        ),
    )

    input_sources: dict[str, str] = Field(
        ...,
        description=(
            "Source identifiers reported by the input adapter, "
            "with satellite and arome keys."
        ),
    )

    grid_latitudes: List[float] = Field(
        ...,
        description="Latitude coordinates for the 41 model-grid rows.",
    )

    grid_longitudes: List[float] = Field(
        ...,
        description="Longitude coordinates for the 41 model-grid columns.",
    )

    satellite_units: List[str] = Field(
        ...,
        description="Units in IR039, IR108, WV062, VIS06 channel order.",
    )

    arome_units: List[str] = Field(
        ...,
        description="Units in ws, p3031, u10, v10 channel order.",
    )

    @field_validator("input_sources")
    @classmethod
    def validate_input_sources(cls, value):
        if set(value) != {"satellite", "arome"}:
            raise ValueError(
                "input_sources must contain satellite and arome."
            )
        if any(not source.strip() for source in value.values()):
            raise ValueError("Input source identifiers must not be empty.")
        return {
            name: source.strip()
            for name, source in value.items()
        }

    @model_validator(mode="after")
    def validate_input_times(self):
        if len(self.input_valid_times) != 3:
            raise ValueError("Exactly three input_valid_times are required.")

        times = self.input_valid_times
        if any(
            value.tzinfo is None or value.utcoffset() is None
            for value in times
        ):
            raise ValueError("Input timestamps must include a timezone.")

        times = [value.astimezone(timezone.utc) for value in times]
        if any(
            value.minute or value.second or value.microsecond
            for value in times
        ):
            raise ValueError("Input timestamps must be exact hourly valid times.")
        if any(
            current - previous != timedelta(hours=1)
            for previous, current in zip(times, times[1:])
        ):
            raise ValueError(
                "Input timestamps must be consecutive hourly frames, oldest first."
            )

        self.input_valid_times = times
        return self


def load_training_input_contract() -> dict:
    try:
        with TRAINING_INPUT_CONTRACT_PATH.open(
            "r",
            encoding="utf-8",
        ) as handle:
            contract = json.load(handle)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                "MeteoNet inference is unavailable: the verified 41x41 training "
                "grid and channel-unit contract is missing."
            ),
        ) from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=503,
            detail="MeteoNet training input contract could not be read.",
        ) from exc

    try:
        latitude = np.asarray(contract["grid"]["latitude"], dtype=np.float64)
        longitude = np.asarray(contract["grid"]["longitude"], dtype=np.float64)
        satellite_units = contract["satellite_units"]
        arome_units = contract["arome_units"]
        satellite_channels = contract["satellite_channels"]
        arome_channels = contract["arome_channels"]
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=503,
            detail="MeteoNet training input contract is incomplete.",
        ) from exc

    if (
        not isinstance(satellite_units, list)
        or not isinstance(arome_units, list)
        or         not isinstance(satellite_channels, list)
        or not isinstance(arome_channels, list)
        or latitude.shape != (41,)
        or longitude.shape != (41,)
        or not np.isfinite(latitude).all()
        or not np.isfinite(longitude).all()
        or not (np.all(np.diff(latitude) > 0) or np.all(np.diff(latitude) < 0))
        or not (np.all(np.diff(longitude) > 0) or np.all(np.diff(longitude) < 0))
        or satellite_channels != SATELLITE_CHANNELS
        or arome_channels != AROME_CHANNELS
        or len(satellite_units) != 4
        or len(arome_units) != 4
        or any(
            not isinstance(unit, str) or not unit.strip()
            for unit in satellite_units + arome_units
        )
    ):
        raise HTTPException(
            status_code=503,
            detail="MeteoNet training input contract failed validation.",
        )

    return contract


def validate_input_metadata(
    request: ForecastRequest,
    contract: dict,
) -> None:
    expected_latitude = np.asarray(
        contract["grid"]["latitude"],
        dtype=np.float64,
    )
    expected_longitude = np.asarray(
        contract["grid"]["longitude"],
        dtype=np.float64,
    )
    latitude = np.asarray(request.grid_latitudes, dtype=np.float64)
    longitude = np.asarray(request.grid_longitudes, dtype=np.float64)

    if latitude.shape != (41,) or longitude.shape != (41,):
        raise ValueError("Input grid must have 41 latitude and longitude coordinates.")
    if (
        not np.isfinite(latitude).all()
        or not np.isfinite(longitude).all()
        or not np.allclose(latitude, expected_latitude, rtol=0, atol=1e-8)
        or not np.allclose(longitude, expected_longitude, rtol=0, atol=1e-8)
    ):
        raise ValueError("Input grid does not match the MeteoNet training grid.")
    if request.satellite_units != contract["satellite_units"]:
        raise ValueError("Satellite units or channel order do not match training.")
    if request.arome_units != contract["arome_units"]:
        raise ValueError("AROME units or channel order do not match training.")


def prepare_inputs(
    satellite_values: list,
    arome_values: list,
) -> tuple[torch.Tensor, torch.Tensor]:
    satellite = np.asarray(satellite_values, dtype=np.float32)
    arome = np.asarray(arome_values, dtype=np.float32)

    if satellite.shape != (3, 4, 41, 41):
        raise ValueError(
            "Satellite must have shape (3, 4, 41, 41). "
            f"Received {satellite.shape}."
        )
    if arome.shape != (3, 4, 41, 41):
        raise ValueError(
            "AROME must have shape (3, 4, 41, 41). "
            f"Received {arome.shape}."
        )
    if not np.isfinite(satellite).all():
        raise ValueError("Satellite contains NaN or Inf.")
    if not np.isfinite(arome).all():
        raise ValueError("AROME contains NaN or Inf.")
    if np.isclose(satellite[:, 0], 382.2, rtol=0, atol=1e-5).any():
        raise ValueError("Satellite IR039 contains the training-invalid 382.2 sentinel.")
    if np.isclose(satellite[:, 3], -1.0, rtol=0, atol=1e-6).any():
        raise ValueError("Satellite VIS06 contains the missing-value -1 sentinel.")

    satellite = (
        satellite - SAT_MEAN.reshape(1, 4, 1, 1)
    ) / SAT_STD.reshape(1, 4, 1, 1)
    arome = (
        arome - AROME_MEAN.reshape(1, 4, 1, 1)
    ) / AROME_STD.reshape(1, 4, 1, 1)

    if not np.isfinite(satellite).all():
        raise ValueError("Satellite normalization produced non-finite values.")
    if not np.isfinite(arome).all():
        raise ValueError("AROME normalization produced non-finite values.")

    return torch.from_numpy(satellite).unsqueeze(0), torch.from_numpy(arome).unsqueeze(0)
    arome: List[
        List[
            List[
                List[float]
            ]
        ]
    ] = Field(
        ...,
        description=(
            "Shape: "
            "(3, 4, 41, 41). "
            "Channels: ws, p3031, u10, v10."
        ),
    )


# ================================================================
# FASTAPI
# ================================================================

app = FastAPI(
    title="MeteoNet Spatiotemporal Forecast API",
    version="1.0.0",
    description=(
        "Inference API for the rebuilt 605,889-parameter "
        "MeteoNet satellite + AROME model."
    ),
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ================================================================
# HEALTH
# ================================================================

@app.get("/health")
def health():

    return {
        "status": "ok",
        "ready": True,
        "model": (
            "Spatiotemporal Gated Fusion"
        ),
        "parameters": PARAMETERS,
        "device": str(DEVICE),
    }


# ================================================================
# MODEL STATUS
# ================================================================

@app.get("/model/status")
def model_status():

    return {
        "architecture": (
            "Spatiotemporal Gated Fusion"
        ),
        "parameters": PARAMETERS,
        "checkpoint_epoch": CHECKPOINT_EPOCH,
        "validation_mae_c": VALIDATION_MAE,
        "validation_rmse_c": VALIDATION_RMSE,
        "target": (
            "Future IR108 brightness temperature"
        ),
        "input_frames": 3,
        "satellite_channels": [
            "IR039",
            "IR108",
            "WV062",
            "VIS06",
        ],
        "arome_channels": [
            "ws",
            "p3031",
            "u10",
            "v10",
        ],
        "grid": [41, 41],
        "forecast_horizon_hours": 1,
        "device": str(DEVICE),
    }


# ================================================================
# BENCHMARK
# ================================================================

@app.get("/model/benchmark")
def model_benchmark():

    return {
        "test_samples": 103,

        "model": {
            "mae_c": 5.094264,
            "rmse_c": 7.227748,
        },

        "persistence": {
            "mae_c": 5.995817,
            "rmse_c": 8.580879,
        },

        "satellite_only_reference": {
            "mae_c": 5.467550,
            "rmse_c": 7.551070,
        },

        "improvement": {
            "vs_persistence_percent": 15.04,
            "vs_satellite_only_percent": 6.83,
        },

        "source": (
            "Rebuilt held-out 103-sample "
            "MeteoNet/AROME evaluation"
        ),
    }


# ================================================================
# FORECAST PREDICTION
# ================================================================

@app.post("/forecast/predict")
def predict_forecast(
    request: ForecastRequest,
):
    contract = load_training_input_contract()
    try:
        validate_input_metadata(request, contract)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        satellite_tensor, arome_tensor = prepare_inputs(
            request.satellite,
            request.arome,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ------------------------------------------------------------
    # Preserve latest observed IR108.
    # Satellite channel index 1 = IR108.
    # ------------------------------------------------------------

    latest_ir108 = np.asarray(
        request.satellite[-1][1],
        dtype=np.float32,
    )
    satellite_tensor = satellite_tensor.to(DEVICE)
    arome_tensor = arome_tensor.to(DEVICE)

    # ------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------

    try:

        with torch.no_grad():

            residual_normalized, gate = model(
                satellite_tensor,
                arome_tensor,
                return_gate=True,
            )

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail=(
                f"Model inference failed: "
                f"{type(exc).__name__}: {exc}"
            ),
        )

    # ------------------------------------------------------------
    # Denormalize residual.
    # ------------------------------------------------------------

    residual_normalized = (
        residual_normalized[
            0,
            0,
        ]
        .float()
        .cpu()
        .numpy()
    )

    residual_c = (
        residual_normalized
        * RESIDUAL_STD
        + RESIDUAL_MEAN
    )

    # ------------------------------------------------------------
    # Reconstruct future IR108.
    # ------------------------------------------------------------

    forecast_ir108 = (
        latest_ir108
        + residual_c
    ).astype(
        np.float32
    )

    gate_mean = float(
        gate.float().mean().item()
    )

    gate_p10 = float(
        torch.quantile(
            gate.float().reshape(-1),
            0.10,
        ).item()
    )

    gate_p90 = float(
        torch.quantile(
            gate.float().reshape(-1),
            0.90,
        ).item()
    )

    if not np.isfinite(
        forecast_ir108
    ).all():
        raise HTTPException(
            status_code=500,
            detail=(
                "Forecast contains NaN or Inf."
            ),
        )

    return {
        "model": (
            "Spatiotemporal Gated Fusion"
        ),

        "checkpoint_epoch":
            CHECKPOINT_EPOCH,

        "target":
            "IR108",

        "forecast_horizon_hours":
            1,

        "observation_time":
            request.input_valid_times[-1].isoformat().replace("+00:00", "Z"),

        "forecast_valid_time":
            (
                request.input_valid_times[-1]
                + timedelta(hours=1)
            ).isoformat().replace("+00:00", "Z"),

        "input_valid_times": [
            value.isoformat().replace("+00:00", "Z")
            for value in request.input_valid_times
        ],

        "input_sources":
            request.input_sources,

        "grid": {
            "height": 41,
            "width": 41,
            "latitude": contract["grid"]["latitude"],
            "longitude": contract["grid"]["longitude"],
        },

        "forecast": {
            "shape": [
                41,
                41,
            ],
            "unit":
                "°C",
            "values":
                forecast_ir108.tolist(),
            "min":
                float(
                    forecast_ir108.min()
                ),
            "max":
                float(
                    forecast_ir108.max()
                ),
            "mean":
                float(
                    forecast_ir108.mean()
                ),
        },

        "gate": {
            "mean":
                gate_mean,
            "p10":
                gate_p10,
            "p90":
                gate_p90,
        },
    }