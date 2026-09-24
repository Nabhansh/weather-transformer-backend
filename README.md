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
