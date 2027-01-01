import unittest

from ev_range import build_trip_features, generate_telemetry


class TelemetryGeneratorTests(unittest.TestCase):
    def test_generation_is_reproducible(self):
        self.assertEqual(generate_telemetry(5, seed=7), generate_telemetry(5, seed=7))

    def test_count_must_be_positive_integer(self):
        for value in (0, -1, True, 1.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                generate_telemetry(value)

    def test_feature_math_and_units(self):
        row = generate_telemetry(1)[0]
        result = build_trip_features([row])[0]
        self.assertAlmostEqual(
            result["consumption_wh_per_km"],
            round(row["energy_used_wh"] / row["distance_km"], 3),
        )
        self.assertGreaterEqual(result["battery_drop_pct"], 0)

    def test_rejects_zero_distance(self):
        row = generate_telemetry(1)[0]
        row["distance_km"] = 0
        with self.assertRaisesRegex(ValueError, "distance_km"):
            build_trip_features([row])

    def test_rejects_boolean_numeric_values(self):
        row = generate_telemetry(1)[0]
        row["avg_speed_kmh"] = True
        with self.assertRaisesRegex(ValueError, "avg_speed_kmh"):
            build_trip_features([row])

    def test_rejects_duplicate_trip_ids(self):
        row = generate_telemetry(1)[0]
        with self.assertRaisesRegex(ValueError, "duplicate trip_id"):
            build_trip_features([row, row])

    def test_empty_input_returns_empty_features(self):
        self.assertEqual(build_trip_features([]), [])


if __name__ == "__main__":
    unittest.main()
