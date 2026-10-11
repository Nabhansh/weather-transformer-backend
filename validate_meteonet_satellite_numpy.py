from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import xarray as xr

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"C:\Users\nabha\Downloads")
FILES = {
    "IR039": ROOT / "IR039_NW_2016.nc",
    "IR108": ROOT / "IR108_NW_2016.nc",
    "WV062": ROOT / "WV062_NW_2016.nc",
    "VIS06": ROOT / "VIS06_NW_2016.nc",
}
TIMES = ["2016-02-15T00", "2016-06-15T12", "2016-10-15T18"]
GRID_LAT = np.linspace(46.25, 51.896, 41)
GRID_LON = np.linspace(-5.842, 2.0, 41)

def bilinear_regular_grid(values, src_lat, src_lon, dst_lat, dst_lon):
    """Bilinear interpolation on a rectilinear grid, implemented with NumPy only."""
    values = np.asarray(values, dtype=np.float64)
    src_lat = np.asarray(src_lat, dtype=np.float64)
    src_lon = np.asarray(src_lon, dtype=np.float64)
    # Make both coordinate axes ascending and reorder the data accordingly.
    if src_lat[0] > src_lat[-1]:
        src_lat = src_lat[::-1]
        values = values[::-1, :]
    if src_lon[0] > src_lon[-1]:
        src_lon = src_lon[::-1]
        values = values[:, ::-1]
    if np.any(np.diff(src_lat) <= 0) or np.any(np.diff(src_lon) <= 0):
        raise ValueError("Source latitude/longitude coordinates must be strictly monotonic.")
    if np.min(dst_lat) < src_lat[0] or np.max(dst_lat) > src_lat[-1]:
        raise ValueError("Target latitude falls outside source grid.")
    if np.min(dst_lon) < src_lon[0] or np.max(dst_lon) > src_lon[-1]:
        raise ValueError("Target longitude falls outside source grid.")

    yi = np.searchsorted(src_lat, dst_lat, side="right") - 1
    xi = np.searchsorted(src_lon, dst_lon, side="right") - 1
    yi = np.clip(yi, 0, len(src_lat) - 2)
    xi = np.clip(xi, 0, len(src_lon) - 2)
    y0, y1 = src_lat[yi], src_lat[yi + 1]
    x0, x1 = src_lon[xi], src_lon[xi + 1]
    wy = ((dst_lat - y0) / (y1 - y0))[:, None]
    wx = ((dst_lon - x0) / (x1 - x0))[None, :]

    q00 = values[yi[:, None], xi[None, :]]
    q01 = values[yi[:, None], (xi + 1)[None, :]]
    q10 = values[(yi + 1)[:, None], xi[None, :]]
    q11 = values[(yi + 1)[:, None], (xi + 1)[None, :]]
    return ((1 - wy) * (1 - wx) * q00 +
            (1 - wy) * wx * q01 +
            wy * (1 - wx) * q10 +
            wy * wx * q11)

def main():
    report = {"checks": {}, "sample_times": TIMES, "errors": []}
    reference_times = None
    for channel, path in FILES.items():
        if not path.is_file():
            report["errors"].append(f"Missing {channel} file: {path}")
            continue
        try:
            with xr.open_dataset(path, decode_times=True) as ds:
                if channel not in ds.data_vars:
                    report["errors"].append(f"{path}: missing variable {channel}")
                    continue
                da = ds[channel]
                times = np.asarray(ds["time"].values).astype("datetime64[h]")
                if reference_times is None:
                    reference_times = times
                elif not np.array_equal(times, reference_times):
                    report["errors"].append(f"{channel}: time coordinate differs from other satellite channels")
                time_ns = np.asarray(ds["time"].values).astype("datetime64[ns]").astype(np.int64)
                diffs_hours = np.diff(time_ns) / 3_600_000_000_000
                channel_report = {
                    "dimensions": {k: int(v) for k, v in ds.sizes.items()},
                    "units_attribute": da.attrs.get("units"),
                    "time_strictly_increasing": bool(np.all(diffs_hours > 0)),
                    "non_hourly_intervals_count": int(np.sum(np.abs(diffs_hours - 1.0) > 1e-8)),
                    "time_start": str(ds["time"].values[0]),
                    "time_end": str(ds["time"].values[-1]),
                    "sampled_values": [],
                }
                lat = np.asarray(ds["lat"].values, dtype=np.float64)
                lon = np.asarray(ds["lon"].values, dtype=np.float64)
                channel_report["latitude_monotonic"] = bool(np.all(np.diff(lat) < 0) or np.all(np.diff(lat) > 0))
                channel_report["longitude_monotonic"] = bool(np.all(np.diff(lon) < 0) or np.all(np.diff(lon) > 0))
                for requested in TIMES:
                    t = np.datetime64(requested, "h")
                    matches = np.flatnonzero(times == t)
                    if len(matches) != 1:
                        channel_report["sampled_values"].append({
                            "time": requested,
                            "error": f"Expected exactly one matching hourly timestamp; found {len(matches)}",
                        })
                        continue
                    source_frame = np.asarray(da.isel(time=int(matches[0])).values, dtype=np.float64)
                    arr = bilinear_regular_grid(source_frame, lat, lon, GRID_LAT, GRID_LON)
                    finite = arr[np.isfinite(arr)]
                    sample = {
                        "time": requested,
                        "shape": list(arr.shape),
                        "finite_fraction": float(np.isfinite(arr).mean()),
                        "nan_count": int(np.isnan(arr).sum()),
                        "positive_inf_count": int(np.isposinf(arr).sum()),
                        "negative_inf_count": int(np.isneginf(arr).sum()),
                    }
                    if finite.size:
                        sample.update({
                            "min": float(finite.min()),
                            "p01": float(np.percentile(finite, 1)),
                            "median": float(np.median(finite)),
                            "p99": float(np.percentile(finite, 99)),
                            "max": float(finite.max()),
                            "count_382_2": int(np.isclose(finite, 382.2, atol=1e-5, rtol=0).sum()),
                            "count_minus_1": int(np.isclose(finite, -1.0, atol=1e-6, rtol=0).sum()),
                        })
                    channel_report["sampled_values"].append(sample)
                report["checks"][channel] = channel_report
        except Exception as exc:
            report["errors"].append(f"{channel}: {type(exc).__name__}: {exc}")
    report["all_satellite_times_identical"] = reference_times is not None and not report["errors"]
    report["target_grid"] = {"shape": [41, 41], "lat_range": [46.25, 51.896], "lon_range": [-5.842, 2.0]}
    print(json.dumps(report, indent=2))
    print("\nNOTE: NumPy-only bilinear interpolation avoids SciPy's blocked _voronoi DLL.")
    if report["errors"]:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
