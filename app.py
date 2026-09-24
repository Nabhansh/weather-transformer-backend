from __future__ import annotations

import asyncio
import json
import os
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import (
    FastAPI,
    Header,
    HTTPException,
)
from fastapi.middleware.cors import CORSMiddleware

from live_pipeline import (
    desired_latest_input_time,
    run_live_forecast,
)


ROOT = Path(
    os.getenv(
        "SERVICE_ROOT",
        "/app",
    )
)

CACHE_DIR = (
    ROOT / "cache"
)

CACHE_FILE = (
    CACHE_DIR / "latest_forecast.json"
)

REFRESH_TOKEN = os.getenv(
    "REFRESH_TOKEN",
    "",
)

CORS_ORIGINS = [
    value.strip()
    for value in os.getenv(
        "CORS_ORIGINS",
        "*",
    ).split(",")
    if value.strip()
]


class ForecastCache:

    def __init__(self):

        CACHE_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.lock = threading.Lock()

        self.latest = None

        self.load()

    def load(self):

        if not CACHE_FILE.exists():
            return

        try:

            with CACHE_FILE.open(
                "r",
                encoding="utf-8",
            ) as handle:

                self.latest = json.load(
                    handle
                )

        except Exception:

            self.latest = None

    def save(
        self,
        payload,
    ):

        temporary = (
            CACHE_FILE.with_suffix(
                ".tmp"
            )
        )

        with temporary.open(
            "w",
            encoding="utf-8",
        ) as handle:

            json.dump(
                payload,
                handle,
            )

        temporary.replace(
            CACHE_FILE
        )

        self.latest = payload

    def needs_refresh(self):

        if self.latest is None:
            return True

        try:

            last_input = datetime.fromisoformat(
                self.latest[
                    "input_valid_times"
                ][-1].replace(
                    "Z",
                    "+00:00",
                )
            )

        except Exception:

            return True

        desired = (
            desired_latest_input_time()
        )

        return last_input < desired

    def refresh(
        self,
    ):

        if not self.lock.acquire(
            blocking=False
        ):
            return self.latest

        try:

            payload = (
                run_live_forecast(
                    ROOT
                )
            )

            self.save(
                payload
            )

            return payload

        finally:

            self.lock.release()

    def refresh_if_stale(
        self,
    ):

        if self.needs_refresh():

            return self.refresh()

        return self.latest


async def refresh_loop(
    cache,
):

    await asyncio.sleep(
        5
    )

    while True:

        try:

            await asyncio.to_thread(
                cache.refresh_if_stale
            )

        except Exception as exc:

            print(
                "Background refresh failed:",
                repr(exc),
                flush=True,
            )

        await asyncio.sleep(
            900
        )


@asynccontextmanager
async def lifespan(
    application,
):

    cache = ForecastCache()

    application.state.cache = cache

    task = asyncio.create_task(
        refresh_loop(
            cache
        )
    )

    yield

    task.cancel()


app = FastAPI(
    title=(
        "Physics-Integrated "
        "Weather Transformer API"
    ),
    version="1.0.0",
    lifespan=lifespan,
)


allow_credentials = (
    "*" not in CORS_ORIGINS
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=allow_credentials,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health")
def health():

    cache = app.state.cache

    ready = (
        cache.latest is not None
    )

    return {
        "status":
            "ok" if ready
            else "initializing",

        "ready":
            ready,

        "model":
            "physics-integrated-weather-transformer",

        "domain":
            "30N-40N, 100W-90W",

        "last_generated_at":
            (
                cache.latest[
                    "generated_at"
                ]
                if ready
                else None
            ),

        "forecast_time":
            (
                cache.latest[
                    "forecast_time"
                ]
                if ready
                else None
            ),
    }


@app.get("/forecast/latest")
def latest_forecast():

    cache = app.state.cache

    if cache.latest is None:

        raise HTTPException(
            status_code=503,
            detail=(
                "Forecast is still "
                "initializing."
            ),
        )

    return cache.latest


@app.get("/forecast/summary")
def forecast_summary():

    cache = app.state.cache

    if cache.latest is None:

        raise HTTPException(
            status_code=503,
            detail=(
                "Forecast is still "
                "initializing."
            ),
        )

    prediction = cache.latest[
        "prediction"
    ]

    channels = cache.latest[
        "channels"
    ]

    summary = {}

    for index, channel in enumerate(
        channels
    ):

        values = prediction[
            index
        ]

        flat = [
            value
            for row in values
            for value in row
        ]

        summary[channel] = {
            "min":
                min(flat),

            "max":
                max(flat),

            "mean":
                sum(flat)
                / len(flat),
        }

    return {
        "forecast_time":
            cache.latest[
                "forecast_time"
            ],

        "channels":
            summary,
    }


@app.post("/forecast/refresh")
async def refresh_forecast(
    authorization: str | None = Header(
        default=None
    )
):

    if REFRESH_TOKEN:

        expected = (
            f"Bearer {REFRESH_TOKEN}"
        )

        if authorization != expected:

            raise HTTPException(
                status_code=401,
                detail="Unauthorized",
            )

    try:

        result = await asyncio.to_thread(
            app.state.cache.refresh
        )

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail=str(exc),
        )

    if result is None:

        raise HTTPException(
            status_code=503,
            detail=(
                "Refresh already in progress."
            ),
        )

    return {
        "status":
            "refreshed",

        "forecast_time":
            result[
                "forecast_time"
            ],

        "generated_at":
            result[
                "generated_at"
            ],
    }
