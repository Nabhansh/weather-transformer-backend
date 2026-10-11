# Production Weather Transformer API

This service wraps the final physics-integrated Weather Transformer.

## Model

Input:

    (3, 6, 41, 41)

Output:

    (6, 41, 41)

Channels:

1. temperature
2. u_wind
3. v_wind
4. specific_humidity
5. geopotential
6. goes_c13

Domain:

    30N-40N
    100W-90W

## API

### Health

GET /health

### Full forecast

GET /forecast/latest

### Summary

GET /forecast/summary

### Manual refresh

POST /forecast/refresh

If REFRESH_TOKEN is configured:

    Authorization: Bearer <token>

The service automatically checks for a newer completed input window every 15 minutes and refreshes the cached forecast when needed.

## Run locally

    python -m pip install -r requirements.txt

    uvicorn app:app --host 0.0.0.0 --port 8000

## Docker

    docker build -t weather-transformer-api .

    docker run \
      -p 8000:8000 \
      -e CORS_ORIGINS=https://your-frontend.example \
      -e REFRESH_TOKEN=your-secret \
      weather-transformer-api

## Important

The trained checkpoint was trained on the North American spatial domain above.

Do not expose a global location selector for this model.

The live satellite source is GOES-19 C13. The training distribution used a GOES-16-era channel, so live operational use has a documented sensor-distribution shift.

## MeteoNet SEVIRI + AROME inference

`meteonet_api.py` serves a separate 605,889-parameter model. Its checkpoint and normalization statistics are present under `models/`. `/forecast/predict` is deliberately unavailable (HTTP 503) until `models/meteonet_training_input_contract.json` contains the verified training grid and channel units. This prevents finite but geographically or physically incompatible arrays from producing a success-shaped forecast. The contract must include the 41 latitude and longitude coordinates, channel lists, and units in model channel order. The API additionally rejects non-hourly timestamps and the IR039 `382.2` and VIS06 `-1` invalid sentinels identified by the training notebook. Missing values are rejected; the API does not fabricate/impute them.

### Verified training facts

The bundled notebook constructs the training arrays from the MeteoNet **North-West France, 2016** archives:

- Satellite files are `IR039_NW_2016.nc`, `IR108_NW_2016.nc`, `WV062_NW_2016.nc`, and `VIS06_NW_2016.nc`. The satellite order is `IR039`, `IR108`, `WV062`, `VIS06`.
- AROME 10 m channels are `ws`, `p3031`, `u10`, `v10`. The channel names/order and saved normalization statistics are verified in the notebook/artifacts. Official documentation defines the 10 m product's wind speed and U/V components in m/s and wind direction in degrees, but the mapping from `p3031` to an exact GRIB parameter and units is not established by the available metadata.
- Inputs are three consecutive hourly frames at `t-3h`, `t-2h`, and `t-1h`; target is IR108 at `t`. The training notebook intersects available satellite/AROME timestamps and checks hourly continuity.
- The grid is constructed with 41 evenly spaced latitude and longitude coordinates from the minimum to maximum `lat` and `lon` in `IR108_NW_2016.nc`; satellite and AROME arrays are linearly interpolated onto it. The coordinates are used directly, with no CRS transform recorded.
- MeteoNet documentation defines IR/WV values as brightness temperature in °C, VIS06 as radiance in percent, and the VIS06 missing marker as `-1`. The notebook handles `IR039=382.2` as invalid and computes train-only median fill values for satellite missing data. Those fill medians are not saved with the checkpoint; this API instead rejects such incomplete frames.

### Exact compatibility blockers

The checkout does not contain the original NetCDF/GRIB files or their coordinate/parameter metadata. Therefore the numeric training-grid coordinates and `p3031` GRIB parameter/unit are not independently verified, and there is no compatible current-input adapter. The historical MeteoNet archive is not a live source and must never be labeled as current. The SEVIRI WMS is rendered imagery and is not a scientific tensor source; the separate GOES/ECMWF pipeline uses another model/domain and is not reusable here.

Authoritative references:

- [MeteoNet satellite data definitions](https://meteofrance.github.io/meteonet/english/data/satellite/)
- [MeteoNet weather-model definitions](https://meteofrance.github.io/meteonet/english/data/weather-models/)
- [NW satellite archive index](https://meteonet.umr-cnrm.fr/dataset/data/NW/satellite/) (historical files, not live observations)
- [NW 2016 AROME 2D archive](https://meteonet.umr-cnrm.fr/dataset/data/NW/weather_models/2D_parameters/NW_weather_models_2D_parameters_2016.tar.gz) (large historical archive)

The immediate next action is to obtain the original training coordinate arrays and AROME GRIB parameter metadata (or a verified export of them), then create the contract sidecar. Only then can a source adapter be implemented and actual inputs tested. Existing tests use synthetic fixtures only for validation and normalization; no real inference or live forecast has succeeded. Do not deploy or describe this checkpoint as operating on current observations until a real source passes the contract and the model returns a verified forecast.
