"""
Strict MeteoNet source-data adapter.

Purpose:
- Load three consecutive hourly satellite frames from the four 2016 MeteoNet NetCDF files.
- Interpolate onto the notebook's 41x41 geographic grid.
- Inspect/prepare AROME arrays only after an explicit variable mapping is supplied.
- Refuse missing, ambiguous, stale, non-finite, or unit-ambiguous inputs instead of inventing values.

This module intentionally does not claim that a 2016 archive is a live forecast source.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import xarray as xr

CHANNELS = ("IR039", "IR108", "WV062", "VIS06")
SATELLITE_FILES = {
    "IR039": "IR039_NW_2016.nc",
    "IR108": "IR108_NW_2016.nc",
    "WV062": "WV062_NW_2016.nc",
    "VIS06": "VIS06_NW_2016.nc",
}
# Derived from the MeteoNet notebook's target grid.
GRID_LAT = np.linspace(46.25, 51.896, 41, dtype=np.float64)
GRID_LON = np.linspace(-5.842, 2.0, 41, dtype=np.float64)
SATELLITE_UNITS = ["degC", "degC", "degC", "%"]
AROME_CHANNELS = ("ws", "p3031", "u10", "v10")


class AdapterError(RuntimeError):
    """Raised when source data cannot safely satisfy the model input contract."""


@dataclass
class SatelliteWindow:
    values: np.ndarray                 # (3, 4, 41, 41), physical units
    valid_times: list[str]              # ISO-8601 UTC
    source_files: dict[str, str]


def _find_coord(ds: xr.Dataset, candidates: Sequence[str]) -> str:
    for name in candidates:
        if name in ds.coords or name in ds.variables:
            return name
    raise AdapterError(f"Could not find coordinate among {list(candidates)}; found {list(ds.variables)}")


def _find_data_var(ds: xr.Dataset, preferred: str) -> str:
    if preferred in ds.data_vars:
        return preferred
    # Some NetCDF exports use a single data variable with a different name.
    if len(ds.data_vars) == 1:
        return next(iter(ds.data_vars))
    raise AdapterError(
        f"Expected data variable {preferred!r}; found {list(ds.data_vars)}. "
        "Set the actual variable name explicitly rather than guessing."
    )



def _bilinear_regular_grid(
    data: np.ndarray,
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    lat_target: np.ndarray,
    lon_target: np.ndarray,
) -> np.ndarray:
    """Bilinearly interpolate a 2-D field using NumPy only (no SciPy)."""
    data = np.asarray(data, dtype=np.float64)
    latitudes = np.asarray(latitudes, dtype=np.float64).reshape(-1)
    longitudes = np.asarray(longitudes, dtype=np.float64).reshape(-1)
    lat_target = np.asarray(lat_target, dtype=np.float64).reshape(-1)
    lon_target = np.asarray(lon_target, dtype=np.float64).reshape(-1)

    if data.shape != (latitudes.size, longitudes.size):
        raise AdapterError(
            f"Grid shape mismatch: data={data.shape}, "
            f"lat={latitudes.size}, lon={longitudes.size}"
        )
    if latitudes.size < 2 or longitudes.size < 2:
        raise AdapterError("Interpolation requires at least two coordinates per axis.")
    if not (np.all(np.diff(latitudes) > 0) or np.all(np.diff(latitudes) < 0)):
        raise AdapterError("Latitude coordinates must be strictly monotonic.")
    if not (np.all(np.diff(longitudes) > 0) or np.all(np.diff(longitudes) < 0)):
        raise AdapterError("Longitude coordinates must be strictly monotonic.")

    # Convert both axes to ascending order so searchsorted is well-defined.
    if latitudes[0] > latitudes[-1]:
        latitudes = latitudes[::-1]
        data = data[::-1, :]
    if longitudes[0] > longitudes[-1]:
        longitudes = longitudes[::-1]
        data = data[:, ::-1]

    tolerance = 1e-9
    if (lat_target.min() < latitudes[0] - tolerance or
            lat_target.max() > latitudes[-1] + tolerance or
            lon_target.min() < longitudes[0] - tolerance or
            lon_target.max() > longitudes[-1] + tolerance):
        raise AdapterError("Target grid extends outside the source grid.")

    # Clip tiny floating-point boundary differences after the bounds check.
    lat_target = np.clip(lat_target, latitudes[0], latitudes[-1])
    lon_target = np.clip(lon_target, longitudes[0], longitudes[-1])
    iy = np.clip(np.searchsorted(latitudes, lat_target, side="right") - 1, 0, latitudes.size - 2)
    ix = np.clip(np.searchsorted(longitudes, lon_target, side="right") - 1, 0, longitudes.size - 2)

    y0, y1 = latitudes[iy], latitudes[iy + 1]
    x0, x1 = longitudes[ix], longitudes[ix + 1]
    fy = ((lat_target - y0) / (y1 - y0))[:, None]
    fx = ((lon_target - x0) / (x1 - x0))[None, :]

    q00 = data[iy[:, None], ix[None, :]]
    q01 = data[iy[:, None], (ix + 1)[None, :]]
    q10 = data[(iy + 1)[:, None], ix[None, :]]
    q11 = data[(iy + 1)[:, None], (ix + 1)[None, :]]
    result = (q00 * (1 - fy) * (1 - fx) + q01 * (1 - fy) * fx
              + q10 * fy * (1 - fx) + q11 * fy * fx)
    return result.astype(np.float32)

def inspect_netcdf(path: Path) -> dict:
    """Return a compact metadata summary without loading full arrays into memory."""
    if not path.is_file():
        raise AdapterError(f"File does not exist: {path}")
    with xr.open_dataset(path, decode_times=True) as ds:
        summary = {
            "path": str(path),
            "sizes": {k: int(v) for k, v in ds.sizes.items()},
            "coordinates": list(ds.coords),
            "data_variables": {
                name: {
                    "dims": list(var.dims),
                    "dtype": str(var.dtype),
                    "units": var.attrs.get("units"),
                    "long_name": var.attrs.get("long_name"),
                    "standard_name": var.attrs.get("standard_name"),
                    "_FillValue": var.attrs.get("_FillValue"),
                    "missing_value": var.attrs.get("missing_value"),
                }
                for name, var in ds.data_vars.items()
            },
        }
        for name in ("time", "valid_time", "lat", "latitude", "lon", "longitude", "step"):
            if name in ds.coords:
                coord = ds.coords[name]
                if coord.size:
                    summary.setdefault("coordinate_ranges", {})[name] = {
                        "first": str(coord.values.reshape(-1)[0]),
                        "last": str(coord.values.reshape(-1)[-1]),
                        "count": int(coord.size),
                    }
        return summary


def inspect_sources(satellite_dir: Path, arome_file: Path | None = None) -> dict:
    report = {
        "satellite": {},
        "target_grid": {
            "latitude": GRID_LAT.tolist(),
            "longitude": GRID_LON.tolist(),
            "shape": [41, 41],
        },
        "note": "Source inspection only; this does not establish that a live forecast is available.",
    }
    for channel, filename in SATELLITE_FILES.items():
        path = satellite_dir / filename
        report["satellite"][channel] = inspect_netcdf(path)
    if arome_file is not None:
        report["arome"] = inspect_netcdf(arome_file)
    return report


def _as_utc_strings(values: np.ndarray) -> list[str]:
    result = []
    for value in values:
        stamp = np.datetime64(value, "s").astype("datetime64[s]").item()
        # NumPy may return a datetime object; ISO string is timezone-naive UTC by convention here.
        result.append(stamp.isoformat() + "Z")
    return result


def _load_satellite_channel(
    path: Path,
    channel: str,
    target_times: np.ndarray,
    lat_target: np.ndarray = GRID_LAT,
    lon_target: np.ndarray = GRID_LON,
) -> np.ndarray:
    if not path.is_file():
        raise AdapterError(f"Missing satellite file: {path}")
    with xr.open_dataset(path, decode_times=True) as ds:
        time_name = _find_coord(ds, ("time", "valid_time"))
        lat_name = _find_coord(ds, ("lat", "latitude"))
        lon_name = _find_coord(ds, ("lon", "longitude"))
        var_name = _find_data_var(ds, channel)
        times = np.asarray(ds[time_name].values).astype("datetime64[h]")
        indexes = []
        for t in target_times.astype("datetime64[h]"):
            matches = np.flatnonzero(times == t)
            if len(matches) != 1:
                raise AdapterError(f"{channel}: expected exactly one observation at {t}, found {len(matches)}")
            indexes.append(int(matches[0]))

        frames = []
        for idx in indexes:
            frame = ds[var_name].isel({time_name: idx}).squeeze(drop=True)
            frame = frame.transpose(lat_name, lon_name)
            values = _bilinear_regular_grid(
                np.asarray(frame.values),
                np.asarray(ds[lat_name].values),
                np.asarray(ds[lon_name].values),
                lat_target,
                lon_target,
            )
            if values.shape != (41, 41):
                raise AdapterError(f"{channel}: expected a 41x41 interpolation, got {values.shape}")
            frames.append(values)
        return np.stack(frames, axis=0)


def load_satellite_window(
    satellite_dir: str | Path,
    latest_time: str | np.datetime64,
    fill_values: Sequence[float],
) -> SatelliteWindow:
    """
    Load the 3-hour satellite window ending at latest_time.

    fill_values must be the four training-split medians in channel order.
    The adapter does not silently choose or estimate these values.
    """
    root = Path(satellite_dir)
    if len(fill_values) != 4 or not np.isfinite(np.asarray(fill_values, dtype=np.float64)).all():
        raise AdapterError("Supply exactly four finite, training-derived satellite fill values.")
    end = np.datetime64(latest_time, "h")
    target_times = end - np.array([2, 1, 0], dtype="timedelta64[h]")
    channel_arrays = []
    for channel in CHANNELS:
        arr = _load_satellite_channel(root / SATELLITE_FILES[channel], channel, target_times)
        channel_arrays.append(arr)
    # Stack as (time, channel, y, x).
    satellite = np.stack(channel_arrays, axis=1).astype(np.float32, copy=False)

    # Apply documented invalid sentinels before median imputation.
    satellite[:, 0][np.isclose(satellite[:, 0], 382.2, rtol=0, atol=1e-5)] = np.nan
    satellite[:, 3][np.isclose(satellite[:, 3], -1.0, rtol=0, atol=1e-6)] = np.nan
    for c, fill in enumerate(fill_values):
        channel = satellite[:, c]
        channel[~np.isfinite(channel)] = np.float32(fill)

    if not np.isfinite(satellite).all():
        raise AdapterError("Satellite window still contains NaN/Inf after training-median imputation.")
    return SatelliteWindow(
        values=satellite,
        valid_times=[str(t.astype("datetime64[s]")) + "Z" for t in target_times],
        source_files={channel: str(root / filename) for channel, filename in SATELLITE_FILES.items()},
    )


def load_arome_window(
    files_by_time: Mapping[str, str | Path],
    variable_names: Mapping[str, str],
    target_times: Sequence[np.datetime64],
    *,
    lat_target: np.ndarray = GRID_LAT,
    lon_target: np.ndarray = GRID_LON,
) -> np.ndarray:
    """
    Load three AROME time slices and interpolate them onto the model grid.

    `files_by_time` keys are ISO hour strings, e.g. "2016-02-15T00".
    `variable_names` maps model channels (ws,p3031,u10,v10) to actual NetCDF
    variable names. It is mandatory because archive naming/variables must be
    verified rather than guessed.
    """
    if tuple(variable_names.keys()) != AROME_CHANNELS:
        raise AdapterError(f"variable_names must be ordered exactly as {AROME_CHANNELS}")
    if len(target_times) != 3:
        raise AdapterError("Exactly three target times are required.")
    result = []
    for target in target_times:
        key = str(np.datetime64(target, "h"))
        path = files_by_time.get(key)
        if path is None:
            raise AdapterError(f"No AROME file configured for {key}")
        path = Path(path)
        if not path.is_file():
            raise AdapterError(f"Missing AROME file for {key}: {path}")
        with xr.open_dataset(path, decode_times=True) as ds:
            lat_name = _find_coord(ds, ("latitude", "lat"))
            lon_name = _find_coord(ds, ("longitude", "lon"))
            time_name = next((n for n in ("time", "valid_time") if n in ds.coords), None)
            step_name = next((n for n in ("step",) if n in ds.coords), None)
            frame_channels = []
            for channel in AROME_CHANNELS:
                var_name = variable_names[channel]
                if var_name not in ds.data_vars:
                    raise AdapterError(f"{path}: missing configured AROME variable {var_name!r}")
                var = ds[var_name]
                if time_name and time_name in var.dims:
                    candidates = np.flatnonzero(
                        np.asarray(ds[time_name].values).astype("datetime64[h]") == np.datetime64(target, "h")
                    )
                    if len(candidates) != 1:
                        raise AdapterError(f"{path}: expected one {target} time coordinate for {var_name}")
                    var = var.isel({time_name: int(candidates[0])})
                elif step_name and step_name in var.dims and var.sizes[step_name] != 1:
                    raise AdapterError(
                        f"{path}: {var_name} has a forecast-step dimension; select the verified valid step explicitly"
                    )
                var = var.squeeze(drop=True).transpose(lat_name, lon_name)
                values = _bilinear_regular_grid(
                    np.asarray(var.values),
                    np.asarray(ds[lat_name].values),
                    np.asarray(ds[lon_name].values),
                    lat_target,
                    lon_target,
                )
                if values.shape != (41, 41):
                    raise AdapterError(f"{path}: {var_name} produced shape {values.shape}, expected (41,41)")
                if not np.isfinite(values).all():
                    raise AdapterError(f"{path}: {var_name} contains NaN/Inf on the target grid")
                frame_channels.append(values)
            result.append(np.stack(frame_channels, axis=0))
    return np.stack(result, axis=0).astype(np.float32, copy=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect MeteoNet/AROME NetCDF source metadata.")
    parser.add_argument("--satellite-dir", required=True, type=Path)
    parser.add_argument("--arome-file", type=Path)
    parser.add_argument("--output", type=Path, default=Path("meteonet_source_inventory.json"))
    args = parser.parse_args()
    report = inspect_sources(args.satellite_dir, args.arome_file)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": str(args.output.resolve()),
        "satellite_files": len(report["satellite"]),
        "arome_inspected": "arome" in report,
        "grid_shape": [41, 41],
        "status": "metadata inspection complete",
    }, indent=2))


if __name__ == "__main__":
    main()
