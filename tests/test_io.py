import json
import tempfile
import unittest
from pathlib import Path

from ev_range import load_trip_records, build_trip_features


CSV_HEADER = (
    "trip_id,distance_km,avg_speed_kmh,ambient_temp_c,elevation_gain_m,"
    "battery_start_pct,battery_end_pct,energy_used_wh\n"
)
CSV_ROW = "trip-1,10,40,22,50,80,75,1800\n"
JSON_ROW = {
    "trip_id": "trip-1",
    "distance_km": 10,
    "avg_speed_kmh": 40,
    "ambient_temp_c": 22,
    "elevation_gain_m": 50,
    "battery_start_pct": 80,
    "battery_end_pct": 75,
    "energy_used_wh": 1800,
}


class TelemetryFileTests(unittest.TestCase):
    def write_file(self, directory, name, content):
        path = Path(directory) / name
        path.write_text(content, encoding="utf-8")
        return path

    def test_loads_csv_and_converts_numeric_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_file(directory, "trips.csv", CSV_HEADER + CSV_ROW)
            rows = load_trip_records(path)
            self.assertEqual(rows[0]["trip_id"], "trip-1")
            self.assertEqual(rows[0]["distance_km"], 10.0)
            self.assertEqual(build_trip_features(rows)[0]["consumption_wh_per_km"], 180.0)

    def test_loads_jsonl_records(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_file(directory, "trips.jsonl", json.dumps(JSON_ROW) + "\n")
            self.assertEqual(load_trip_records(path), [JSON_ROW])

    def test_rejects_duplicate_csv_headers(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_file(directory, "trips.csv", "trip_id,trip_id\n")
            with self.assertRaisesRegex(ValueError, "duplicate CSV column"):
                load_trip_records(path)

    def test_rejects_missing_csv_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_file(directory, "trips.csv", "trip_id,distance_km\ntrip-1,10\n")
            with self.assertRaisesRegex(ValueError, "missing CSV columns"):
                load_trip_records(path)

    def test_rejects_non_numeric_csv_values_with_line_number(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_file(directory, "trips.csv", CSV_HEADER + "trip-1,ten,40,22,50,80,75,1800\n")
            with self.assertRaisesRegex(ValueError, r"trips.csv:2: distance_km"):
                load_trip_records(path)

    def test_rejects_extra_csv_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_file(directory, "trips.csv", CSV_HEADER + CSV_ROW.rstrip() + ",extra\n")
            with self.assertRaisesRegex(ValueError, "too many CSV values"):
                load_trip_records(path)

    def test_rejects_malformed_jsonl_with_line_number(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_file(directory, "trips.jsonl", "{}\n{broken}\n")
            with self.assertRaisesRegex(ValueError, r"trips.jsonl:2: invalid JSON"):
                load_trip_records(path)

    def test_rejects_non_object_jsonl_records(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_file(directory, "trips.jsonl", "[1, 2, 3]\n")
            with self.assertRaisesRegex(ValueError, "must be an object"):
                load_trip_records(path)

    def test_rejects_unknown_file_extension(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_file(directory, "trips.txt", "not telemetry")
            with self.assertRaisesRegex(ValueError, "unsupported telemetry format"):
                load_trip_records(path)


if __name__ == "__main__":
    unittest.main()
