import unittest
from ev_range import build_trip_features, estimate_range_km, generate_telemetry


class PipelineTests(unittest.TestCase):
    def test_seeded_generation_is_reproducible(self):
        self.assertEqual(generate_telemetry(5, seed=4), generate_telemetry(5, seed=4))

    def test_generator_rejects_invalid_counts(self):
        for value in (0, -1, True, 1.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                generate_telemetry(value)

    def test_feature_consumption_units(self):
        row = generate_telemetry(1)[0]
        result = build_trip_features([row])[0]
        self.assertAlmostEqual(result["consumption_wh_per_km"], round(row["energy_used_wh"] / row["distance_km"], 3))

    def test_rejects_non_mapping_trip_records_with_row_number(self):
        for invalid in (None, [], "not-a-record", 42):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, r"row 1: each trip must be a mapping"):
                    build_trip_features([invalid])

    def test_rejects_invalid_distance_and_boolean(self):
        row = generate_telemetry(1)[0]
        row["distance_km"] = 0
        with self.assertRaisesRegex(ValueError, "distance_km"):
            build_trip_features([row])
        row = generate_telemetry(1)[0]
        row["avg_speed_kmh"] = True
        with self.assertRaisesRegex(ValueError, "avg_speed_kmh"):
            build_trip_features([row])

    def test_rejects_duplicate_id_and_invalid_soc(self):
        row = generate_telemetry(1)[0]
        with self.assertRaisesRegex(ValueError, "duplicate trip_id"):
            build_trip_features([row, row])
        row["battery_end_pct"] = 101
        with self.assertRaisesRegex(ValueError, "battery percentages"):
            build_trip_features([row])

    def test_empty_input(self):
        self.assertEqual(build_trip_features([]), [])

    def test_range_formula(self):
        self.assertEqual(estimate_range_km(usable_battery_kwh=4, consumption_wh_per_km=200, reserve_pct=10), 18.0)

    def test_range_validation(self):
        for kwargs in ({"usable_battery_kwh": 0, "consumption_wh_per_km": 200},
                       {"usable_battery_kwh": 4, "consumption_wh_per_km": 0},
                       {"usable_battery_kwh": 4, "consumption_wh_per_km": 200, "reserve_pct": 100},
                       {"usable_battery_kwh": True, "consumption_wh_per_km": 200}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                estimate_range_km(**kwargs)


if __name__ == "__main__":
    unittest.main()
