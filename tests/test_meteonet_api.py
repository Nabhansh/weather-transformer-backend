from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from fastapi import HTTPException
from pydantic import ValidationError

import meteonet_api


def make_request(**overrides):
    satellite = np.broadcast_to(
        meteonet_api.SAT_MEAN.reshape(1, 4, 1, 1),
        (3, 4, 41, 41),
    ).tolist()
    arome = np.broadcast_to(
        meteonet_api.AROME_MEAN.reshape(1, 4, 1, 1),
        (3, 4, 41, 41),
    ).tolist()
    values = {
        "satellite": satellite,
        "arome": arome,
        "input_valid_times": [
            "2026-10-10T10:00:00Z",
            "2026-10-10T11:00:00Z",
            "2026-10-10T12:00:00Z",
        ],
        "input_sources": {
            "satellite": "SEVIRI provider",
            "arome": "AROME provider",
        },
        "grid_latitudes": np.linspace(46.0, 52.0, 41).tolist(),
        "grid_longitudes": np.linspace(-6.0, 2.0, 41).tolist(),
        "satellite_units": ["degC", "degC", "degC", "%"],
        "arome_units": ["m/s", "degree", "m/s", "m/s"],
    }
    values.update(overrides)
    return meteonet_api.ForecastRequest(**values)


class MeteoNetInputTests(unittest.TestCase):
    def make_contract(self, request):
        return {
            "grid": {
                "latitude": request.grid_latitudes.copy(),
                "longitude": request.grid_longitudes.copy(),
            },
            "satellite_units": request.satellite_units.copy(),
            "arome_units": request.arome_units.copy(),
            "satellite_channels": meteonet_api.SATELLITE_CHANNELS.copy(),
            "arome_channels": meteonet_api.AROME_CHANNELS.copy(),
        }

    def test_hourly_timestamps_are_normalized_to_utc(self):
        request = make_request(
            input_valid_times=[
                "2026-10-10T12:00:00+02:00",
                "2026-10-10T11:00:00Z",
                "2026-10-10T12:00:00Z",
            ]
        )

        self.assertEqual(
            request.input_valid_times,
            [
                datetime(2026, 10, 10, 10, tzinfo=timezone.utc),
                datetime(2026, 10, 10, 11, tzinfo=timezone.utc),
                datetime(2026, 10, 10, 12, tzinfo=timezone.utc),
            ],
        )

    def test_rejects_unaligned_or_timezone_naive_timestamps(self):
        with self.assertRaises(ValidationError):
            make_request(
                input_valid_times=[
                    "2026-10-10T10:00:00Z",
                    "2026-10-10T11:30:00Z",
                    "2026-10-10T12:00:00Z",
                ]
            )

        with self.assertRaises(ValidationError):
            make_request(
                input_valid_times=[
                    "2026-10-10T10:00:00",
                    "2026-10-10T11:00:00Z",
                    "2026-10-10T12:00:00Z",
                ]
            )

    def test_requires_both_input_source_identifiers(self):
        with self.assertRaises(ValidationError):
            make_request(input_sources={"satellite": "SEVIRI"})

    def test_preprocessing_applies_saved_normalization(self):
        satellite = np.broadcast_to(
            meteonet_api.SAT_MEAN.reshape(1, 4, 1, 1),
            (3, 4, 41, 41),
        )
        arome = np.broadcast_to(
            meteonet_api.AROME_MEAN.reshape(1, 4, 1, 1),
            (3, 4, 41, 41),
        )

        satellite_tensor, arome_tensor = meteonet_api.prepare_inputs(
            satellite,
            arome,
        )

        self.assertEqual(tuple(satellite_tensor.shape), (1, 3, 4, 41, 41))
        self.assertEqual(tuple(arome_tensor.shape), (1, 3, 4, 41, 41))
        self.assertTrue(np.allclose(satellite_tensor.numpy(), 0))
        self.assertTrue(np.allclose(arome_tensor.numpy(), 0))

    def test_preprocessing_rejects_bad_shape_and_missing_values(self):
        with self.assertRaisesRegex(ValueError, "Satellite must have shape"):
            meteonet_api.prepare_inputs(
                np.zeros((3, 4, 40, 41)),
                np.zeros((3, 4, 41, 41)),
            )

        satellite = np.zeros((3, 4, 41, 41))
        satellite[0, 0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "Satellite contains NaN or Inf"):
            meteonet_api.prepare_inputs(
                satellite,
                np.zeros((3, 4, 41, 41)),
            )

    def test_preprocessing_rejects_satellite_missing_sentinels(self):
        satellite = np.zeros((3, 4, 41, 41))
        satellite[0, 0, 0, 0] = 382.2
        with self.assertRaisesRegex(ValueError, "IR039.*sentinel"):
            meteonet_api.prepare_inputs(
                satellite,
                np.zeros((3, 4, 41, 41)),
            )

        satellite[0, 0, 0, 0] = 0
        satellite[0, 3, 0, 0] = -1
        with self.assertRaisesRegex(ValueError, "VIS06.*sentinel"):
            meteonet_api.prepare_inputs(
                satellite,
                np.zeros((3, 4, 41, 41)),
            )

    def test_grid_and_units_must_match_the_training_contract(self):
        request = make_request()
        contract = self.make_contract(request)
        meteonet_api.validate_input_metadata(request, contract)

        request.grid_latitudes[0] += 0.01
        with self.assertRaisesRegex(ValueError, "training grid"):
            meteonet_api.validate_input_metadata(request, contract)

        request = make_request()
        request.arome_units[1] = "unknown"
        with self.assertRaisesRegex(ValueError, "AROME units"):
            meteonet_api.validate_input_metadata(request, contract)

    def test_model_executes_with_validated_test_contract(self):
        request = make_request()
        contract = self.make_contract(request)
        with patch.object(
            meteonet_api,
            "load_training_input_contract",
            return_value=contract,
        ):
            result = meteonet_api.predict_forecast(request)

        self.assertEqual(result["observation_time"], "2026-10-10T12:00:00Z")
        self.assertEqual(result["forecast_valid_time"], "2026-10-10T13:00:00Z")
        self.assertEqual(result["input_valid_times"], [
            "2026-10-10T10:00:00Z",
            "2026-10-10T11:00:00Z",
            "2026-10-10T12:00:00Z",
        ])
        self.assertEqual(result["input_sources"], request.input_sources)
        self.assertEqual(np.asarray(result["forecast"]["values"]).shape, (41, 41))
        self.assertTrue(np.isfinite(result["forecast"]["values"]).all())

    def test_inference_is_unavailable_without_verified_contract(self):
        request = make_request()
        with TemporaryDirectory() as temp_dir:
            missing_contract = Path(temp_dir) / "missing-contract.json"
            with patch.object(
                meteonet_api,
                "TRAINING_INPUT_CONTRACT_PATH",
                missing_contract,
            ):
                with self.assertRaises(HTTPException) as raised:
                    meteonet_api.predict_forecast(request)

        self.assertEqual(raised.exception.status_code, 503)
        self.assertIn("training grid and channel-unit contract", raised.exception.detail)


if __name__ == "__main__":
    unittest.main()
