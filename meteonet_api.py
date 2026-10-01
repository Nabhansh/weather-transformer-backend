from __future__ import annotations

import os
from pathlib import Path
from typing import List

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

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

    satellite = np.asarray(
        request.satellite,
        dtype=np.float32,
    )

    arome = np.asarray(
        request.arome,
        dtype=np.float32,
    )

    # ------------------------------------------------------------
    # Validate shapes
    # ------------------------------------------------------------

    if satellite.shape != (
        3,
        4,
        41,
        41,
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                "Satellite must have shape "
                "(3, 4, 41, 41). "
                f"Received {satellite.shape}."
            ),
        )

    if arome.shape != (
        3,
        4,
        41,
        41,
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                "AROME must have shape "
                "(3, 4, 41, 41). "
                f"Received {arome.shape}."
            ),
        )

    if not np.isfinite(
        satellite
    ).all():
        raise HTTPException(
            status_code=400,
            detail="Satellite contains NaN or Inf.",
        )

    if not np.isfinite(
        arome
    ).all():
        raise HTTPException(
            status_code=400,
            detail="AROME contains NaN or Inf.",
        )

    # ------------------------------------------------------------
    # Preserve latest observed IR108.
    # Satellite channel index 1 = IR108.
    # ------------------------------------------------------------

    latest_ir108 = satellite[-1, 1].astype(np.float32)

    # ------------------------------------------------------------
    # Normalize inputs using train-only statistics.
    # ------------------------------------------------------------

    satellite_normalized = (
        satellite
        - SAT_MEAN.reshape(
            1,
            4,
            1,
            1,
        )
    ) / SAT_STD.reshape(
        1,
        4,
        1,
        1,
    )

    arome_normalized = (
        arome
        - AROME_MEAN.reshape(
            1,
            4,
            1,
            1,
        )
    ) / AROME_STD.reshape(
        1,
        4,
        1,
        1,
    )

    if not np.isfinite(
        satellite_normalized
    ).all():
        raise HTTPException(
            status_code=400,
            detail=(
                "Satellite normalization "
                "produced non-finite values."
            ),
        )

    if not np.isfinite(
        arome_normalized
    ).all():
        raise HTTPException(
            status_code=400,
            detail=(
                "AROME normalization "
                "produced non-finite values."
            ),
        )

    # ------------------------------------------------------------
    # Tensor conversion
    # ------------------------------------------------------------

    satellite_tensor = torch.from_numpy(
        satellite_normalized
    ).unsqueeze(0).to(
        DEVICE
    )

    arome_tensor = torch.from_numpy(
        arome_normalized
    ).unsqueeze(0).to(
        DEVICE
    )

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

        "grid": {
            "height": 41,
            "width": 41,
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