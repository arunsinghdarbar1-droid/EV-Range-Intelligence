"""Load EV trip records from CSV or JSON Lines files."""
import csv
import json
from pathlib import Path
from collections.abc import Mapping

_NUMERIC_FIELDS = (
    "distance_km", "avg_speed_kmh", "ambient_temp_c", "elevation_gain_m",
    "battery_start_pct", "battery_end_pct", "energy_used_wh",
)
_REQUIRED_FIELDS = ("trip_id", *_NUMERIC_FIELDS)


def load_trip_records(path):
    """Load trip records from a .csv or .jsonl file.

    CSV numeric columns are converted to floats. JSONL values retain their
    JSON types so the feature validator can reject booleans and bad numbers.
    """
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix == ".csv":
        return _load_csv(source)
    if suffix in {".jsonl", ".ndjson"}:
        return _load_jsonl(source)
    raise ValueError("unsupported telemetry format; use .csv or .jsonl")


def _load_csv(source):
    records = []
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        headers = reader.fieldnames
        if not headers:
            raise ValueError(f"{source}: CSV is empty or has no header")
        if len(headers) != len(set(headers)):
            raise ValueError(f"{source}: duplicate CSV column names")
        missing = [name for name in _REQUIRED_FIELDS if name not in headers]
        if missing:
            raise ValueError(f"{source}: missing CSV columns: {', '.join(missing)}")
        for line_number, row in enumerate(reader, start=2):
            if None in row:
                raise ValueError(f"{source}:{line_number}: too many CSV values")
            record = {"trip_id": row["trip_id"]}
            for field in _NUMERIC_FIELDS:
                try:
                    record[field] = float(row[field])
                except (TypeError, ValueError):
                    raise ValueError(
                        f"{source}:{line_number}: {field} must be numeric"
                    ) from None
            records.append(record)
    return records


def _load_jsonl(source):
    records = []
    with source.open("r", encoding="utf-8-sig") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            if not raw_line.strip():
                continue
            try:
                record = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{source}:{line_number}: invalid JSON ({exc.msg})"
                ) from None
            if not isinstance(record, Mapping):
                raise ValueError(
                    f"{source}:{line_number}: each JSONL record must be an object"
                )
            records.append(record)
    return records
