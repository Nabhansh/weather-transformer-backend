from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import boto3
import numpy as np
import torch
import xarray as xr

from botocore import UNSIGNED
from botocore.config import Config
from ecmwf.opendata import Client
from pyproj import Proj, Transformer


LAT_NORTH = 40.0
LAT_SOUTH = 30.0
LON_WEST = -100.0
LON_EAST = -90.0

TARGET_LAT = np.linspace(
    LAT_NORTH,
    LAT_SOUTH,
    41,
    dtype=np.float32,
)

TARGET_LON = np.linspace(
    LON_WEST,
    LON_EAST,
    41,
    dtype=np.float32,
)

CHANNELS = [
    "temperature",
    "u_wind",
    "v_wind",
    "specific_humidity",
    "geopotential",
    "goes_c13",
]

GOES_BUCKET = "noaa-goes19"
GOES_PRODUCT = "ABI-L2-MCMIPC"


def latest_completed_anchor():
    now = datetime.now(timezone.utc)

    safe_now = now - timedelta(
        minutes=30
    )

    hour = (
        safe_now.hour // 3
    ) * 3

    return safe_now.replace(
        hour=hour,
        minute=0,
        second=0,
        microsecond=0,
    )


def build_model_window():
    anchor = latest_completed_anchor()

    s3 = boto3.client(
        "s3",
        region_name="us-east-1",
        config=Config(
            signature_version=UNSIGNED
        ),
    )

    for candidate_offset in range(0, 12):

        end_time = (
            anchor
            - timedelta(
                hours=3 * candidate_offset
            )
        )

        valid_times = [
            end_time - timedelta(hours=12),
            end_time - timedelta(hours=6),
            end_time,
        ]

        matches = []

        good = True

        for target in valid_times:

            match = find_goes_file(
                s3,
                target,
            )

            if match is None:
                good = False
                break

            matches.append(
                match
            )

        if good:
            return (
                valid_times,
                matches,
            )

    raise RuntimeError(
        "Could not find three synchronized "
        "GOES-19 observations on a 6-hour "
        "cadence within the recent window."
    )


def parse_goes_start_time(key):
    match = re.search(
        r"_s(\d{14})_",
        key,
    )

    if match is None:
        return None

    stamp = match.group(1)

    return datetime.strptime(
        stamp[:13],
        "%Y%j%H%M%S",
    ).replace(
        tzinfo=timezone.utc
    )


def find_goes_file(
    s3,
    target,
    max_difference_minutes=15,
):

    candidates = []

    for hour_offset in [-1, 0, 1]:

        probe = (
            target
            + timedelta(
                hours=hour_offset
            )
        )

        prefix = (
            f"{GOES_PRODUCT}/"
            f"{probe.year}/"
            f"{probe.timetuple().tm_yday:03d}/"
            f"{probe.hour:02d}/"
        )

        paginator = s3.get_paginator(
            "list_objects_v2"
        )

        try:

            for page in paginator.paginate(
                Bucket=GOES_BUCKET,
                Prefix=prefix,
            ):

                for item in page.get(
                    "Contents",
                    [],
                ):

                    key = item["Key"]

                    if not key.endswith(
                        ".nc"
                    ):
                        continue

                    start = (
                        parse_goes_start_time(
                            key
                        )
                    )

                    if start is None:
                        continue

                    difference = abs(
                        (
                            start - target
                        ).total_seconds()
                    )

                    candidates.append(
                        (
                            difference,
                            start,
                            key,
                        )
                    )

        except Exception:
            continue

    if not candidates:
        return None

    candidates.sort(
        key=lambda item: item[0]
    )

    difference, actual, key = candidates[0]

    if (
        difference / 60.0
        > max_difference_minutes
    ):
        return None

    return {
        "target": target,
        "actual": actual,
        "key": key,
    }


def choose_ecmwf_run(valid_times):
    first = valid_times[0]

    run_hour = (
        first.hour // 6
    ) * 6

    return first.replace(
        hour=run_hour,
        minute=0,
        second=0,
        microsecond=0,
    )


def download_ecmwf(
    valid_times,
    output_dir,
):

    run_time = choose_ecmwf_run(
        valid_times
    )

    steps = [
        int(
            (
                valid - run_time
            ).total_seconds()
            // 3600
        )
        for valid in valid_times
    ]

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    target = (
        output_dir
        / (
            "ecmwf_"
            f"{run_time.strftime('%Y%m%d_%H')}Z_"
            + "_".join(
                str(step)
                for step in steps
            )
            + ".grib2"
        )
    )

    client = Client(
        source="aws",
        model="ifs",
        resol="0p25",
    )

    if not target.exists():

        client.retrieve(
            date=run_time.strftime(
                "%Y-%m-%d"
            ),
            time=run_time.hour,
            type="fc",
            stream="oper",
            step=steps,
            levtype="pl",
            levelist=500,
            param=[
                "z",
                "t",
                "u",
                "v",
                "q",
            ],
            target=str(target),
        )

    return target, run_time


def crop_ecmwf(
    grib_file,
):

    ds = xr.open_dataset(
        grib_file,
        engine="cfgrib",
    )

    lat = ds[
        "latitude"
    ].values

    lon = ds[
        "longitude"
    ].values

    lon_signed = (
        (lon + 180.0) % 360.0
    ) - 180.0

    lon_order = np.argsort(
        lon_signed
    )

    lon_sorted = lon_signed[
        lon_order
    ]

    lat_indices = np.array([
        np.argmin(
            np.abs(
                lat - value
            )
        )
        for value in TARGET_LAT
    ])

    lon_indices_sorted = np.array([
        np.argmin(
            np.abs(
                lon_sorted - value
            )
        )
        for value in TARGET_LON
    ])

    lon_indices = lon_order[
        lon_indices_sorted
    ]

    mapping = {
        "temperature": "t",
        "u_wind": "u",
        "v_wind": "v",
        "specific_humidity": "q",
        "geopotential": "z",
    }

    fields = {}

    for name, source in mapping.items():

        values = ds[
            source
        ].values

        values = values[
            :,
            lat_indices,
            :,
        ]

        values = values[
            :,
            :,
            lon_indices,
        ]

        values = np.asarray(
            values,
            dtype=np.float32,
        )

        if values.shape != (
            3,
            41,
            41,
        ):
            raise RuntimeError(
                f"ECMWF {name} has "
                f"shape {values.shape}"
            )

        fields[name] = values

    actual_valid_times = [
        np.datetime_as_string(
            value,
            unit="s",
        )
        + "Z"
        for value in ds[
            "valid_time"
        ].values
    ]

    return (
        fields,
        actual_valid_times,
    )


def download_goes_frames(
    matches,
    output_dir,
):

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    s3 = boto3.client(
        "s3",
        region_name="us-east-1",
        config=Config(
            signature_version=UNSIGNED
        ),
    )

    files = []

    for match in matches:

        local_file = (
            output_dir
            / Path(
                match["key"]
            ).name
        )

        if not local_file.exists():

            s3.download_file(
                GOES_BUCKET,
                match["key"],
                str(local_file),
            )

        files.append(
            (
                local_file,
                match,
            )
        )

    return files


def regrid_goes_c13(
    goes_files,
):

    geographic = Proj(
        "+proj=longlat "
        "+a=6378137 "
        "+rf=298.257223563 "
        "+no_defs"
    )

    frames = []

    metadata = []

    for local_file, match in goes_files:

        ds = xr.open_dataset(
            local_file
        )

        c13 = ds[
            "CMI_C13"
        ]

        projection = ds[
            "goes_imager_projection"
        ]

        height = float(
            projection.attrs[
                "perspective_point_height"
            ]
        )

        semi_major = float(
            projection.attrs[
                "semi_major_axis"
            ]
        )

        semi_minor = float(
            projection.attrs[
                "semi_minor_axis"
            ]
        )

        longitude_origin = float(
            projection.attrs[
                "longitude_of_projection_origin"
            ]
        )

        sweep = projection.attrs.get(
            "sweep_angle_axis",
            "x",
        )

        geos = Proj(
            proj="geos",
            h=height,
            lon_0=longitude_origin,
            a=semi_major,
            b=semi_minor,
            sweep=sweep,
            units="m",
        )

        transformer = Transformer.from_proj(
            geographic,
            geos,
            always_xy=True,
        )

        lon_grid, lat_grid = np.meshgrid(
            TARGET_LON,
            TARGET_LAT,
        )

        x_m, y_m = transformer.transform(
            lon_grid,
            lat_grid,
        )

        x_rad = x_m / height
        y_rad = y_m / height

        c13 = c13.sortby("x")
        c13 = c13.sortby("y")

        if "t" in c13.dims:

            c13 = c13.squeeze(
                "t",
                drop=True,
            )

        values = np.full(
            (41, 41),
            np.nan,
            dtype=np.float32,
        )

        for row in range(41):

            sampled = c13.interp(
                x=xr.DataArray(
                    x_rad[row],
                    dims="points",
                ),
                y=xr.DataArray(
                    y_rad[row],
                    dims="points",
                ),
                method="linear",
            )

            values[row] = np.asarray(
                sampled.values,
                dtype=np.float32,
            )

        finite_fraction = (
            np.isfinite(
                values
            ).mean()
        )

        if finite_fraction < 0.95:

            raise RuntimeError(
                "GOES C13 contains too many "
                "missing values."
            )

        missing = ~np.isfinite(
            values
        )

        if missing.any():

            nearest = c13.interp(
                x=xr.DataArray(
                    x_rad[missing],
                    dims="points",
                ),
                y=xr.DataArray(
                    y_rad[missing],
                    dims="points",
                ),
                method="nearest",
            )

            values[
                missing
            ] = np.asarray(
                nearest.values,
                dtype=np.float32,
            )

        if not np.isfinite(
            values
        ).all():

            raise RuntimeError(
                "GOES C13 contains NaN/Inf."
            )

        frames.append(
            values
        )

        metadata.append(
            {
                "target_time":
                    match[
                        "target"
                    ].isoformat(),

                "actual_time":
                    match[
                        "actual"
                    ].isoformat(),

                "s3_key":
                    match["key"],
            }
        )

    result = np.stack(
        frames,
        axis=0,
    ).astype(
        np.float32
    )

    if result.shape != (
        3,
        41,
        41,
    ):
        raise RuntimeError(
            f"GOES result has "
            f"shape {result.shape}"
        )

    return result, metadata


def load_normalization(
    stats_file,
):

    stats = np.load(
        stats_file
    )

    mean = stats[
        "mean"
    ].astype(
        np.float32
    )

    std = stats[
        "std"
    ].astype(
        np.float32
    )

    if mean.shape != (6,):
        raise RuntimeError(
            "Invalid normalization mean."
        )

    if std.shape != (6,):
        raise RuntimeError(
            "Invalid normalization std."
        )

    return mean, std


def load_model(
    model_dir,
    device,
):

    import sys

    sys.path.insert(
        0,
        str(model_dir)
    )

    from weather_transformer import (
        WeatherTransformer
    )

    model = WeatherTransformer(
        in_channels=6,
        out_channels=6,
        grid_size=41,
        patch_size=16,
        spatial_dim=128,
        temporal_dim=128,
        spatial_depth=6,
        temporal_depth=4,
        spatial_heads=4,
        temporal_heads=4,
        max_timesteps=16,
        dropout=0.2,
    ).to(device)

    checkpoint = torch.load(
        model_dir
        / "weather_transformer_physics_best.pt",
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    model.eval()

    return model


def run_live_forecast(
    root_dir,
):

    root_dir = Path(
        root_dir
    )

    cache_dir = (
        root_dir / "cache"
    )

    model_dir = (
        root_dir / "model"
    )

    data_dir = (
        root_dir / "data"
    )

    ecmwf_dir = (
        cache_dir / "ecmwf"
    )

    goes_dir = (
        cache_dir / "goes"
    )

    cache_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    ecmwf_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    goes_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    valid_times, goes_matches = (
        build_model_window()
    )

    grib_file, ecmwf_run = (
        download_ecmwf(
            valid_times,
            ecmwf_dir,
        )
    )

    ecmwf_fields, actual_valid_times = (
        crop_ecmwf(
            grib_file
        )
    )

    goes_files = (
        download_goes_frames(
            goes_matches,
            goes_dir,
        )
    )

    c13, goes_metadata = (
        regrid_goes_c13(
            goes_files
        )
    )

    raw = np.stack(
        [
            ecmwf_fields[
                "temperature"
            ],
            ecmwf_fields[
                "u_wind"
            ],
            ecmwf_fields[
                "v_wind"
            ],
            ecmwf_fields[
                "specific_humidity"
            ],
            ecmwf_fields[
                "geopotential"
            ],
            c13,
        ],
        axis=1,
    ).astype(
        np.float32
    )

    if raw.shape != (
        3,
        6,
        41,
        41,
    ):
        raise RuntimeError(
            f"Invalid live input "
            f"shape: {raw.shape}"
        )

    mean, std = load_normalization(
        data_dir
        / "normalization_stats.npz"
    )

    normalized = (
        raw
        - mean.reshape(
            1,
            6,
            1,
            1,
        )
    ) / std.reshape(
        1,
        6,
        1,
        1,
    )

    if not np.isfinite(
        normalized
    ).all():

        raise RuntimeError(
            "Normalized input contains "
            "non-finite values."
        )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model = load_model(
        model_dir,
        device,
    )

    x = torch.from_numpy(
        normalized
    ).unsqueeze(
        0
    ).to(device)

    with torch.no_grad():

        prediction = (
            model(x)
            .squeeze(0)
            .cpu()
            .numpy()
            .astype(np.float32)
        )

    prediction = (
        prediction
        * std.reshape(
            6,
            1,
            1,
        )
        + mean.reshape(
            6,
            1,
            1,
        )
    )

    if prediction.shape != (
        6,
        41,
        41,
    ):
        raise RuntimeError(
            f"Invalid prediction shape "
            f"{prediction.shape}"
        )

    if not np.isfinite(
        prediction
    ).all():

        raise RuntimeError(
            "Prediction contains "
            "NaN/Inf."
        )

    last_input = (
        datetime.fromisoformat(
            actual_valid_times[-1].replace(
                "Z",
                "+00:00",
            )
        )
    )

    forecast_time = (
        last_input
        + timedelta(hours=6)
    )

    return {
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "ecmwf_run": ecmwf_run.isoformat(),

        "input_valid_times":
            actual_valid_times,

        "forecast_time":
            forecast_time.isoformat(),

        "domain": {
            "latitude_north":
                LAT_NORTH,

            "latitude_south":
                LAT_SOUTH,

            "longitude_west":
                LON_WEST,

            "longitude_east":
                LON_EAST,
        },

        "grid": {
            "latitude":
                TARGET_LAT.tolist(),

            "longitude":
                TARGET_LON.tolist(),
        },

        "channels": CHANNELS,

        "goes_metadata":
            goes_metadata,

        "prediction":
            prediction.tolist(),
    }


def desired_latest_input_time():
    return latest_completed_anchor()
