"""Validated feature engineering for trip-level EV telemetry."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

_REQUIRED = (
    "trip_id",
    "distance_km",
    "avg_speed_kmh",
    "ambient_temp_c",
    "elevation_gain_m",
    "battery_start_pct",
    "battery_end_pct",
    "energy_used_wh",
)


def _number(record: Mapping[str, Any], key: str) -> float:
    value = record[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a finite number")
    result = float(value)
    if not __import__("math").isfinite(result):
        raise ValueError(f"{key} must be a finite number")
    return result


def build_trip_features(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Convert raw trip rows into model-ready, unit-labelled numeric features.

    Invalid rows fail loudly rather than silently contaminating model input.
    The function does not infer real-world battery capacity or predict range.
    """
    features: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for row_number, record in enumerate(records, start=1):
        missing = [key for key in _REQUIRED if key not in record]
        if missing:
            raise ValueError(f"row {row_number} missing fields: {', '.join(missing)}")

        trip_id = record["trip_id"]
        if not isinstance(trip_id, str) or not trip_id.strip():
            raise ValueError(f"row {row_number} trip_id must be a non-empty string")
        if trip_id in seen_ids:
            raise ValueError(f"duplicate trip_id: {trip_id}")
        seen_ids.add(trip_id)

        distance = _number(record, "distance_km")
        speed = _number(record, "avg_speed_kmh")
        temperature = _number(record, "ambient_temp_c")
        elevation = _number(record, "elevation_gain_m")
        start_pct = _number(record, "battery_start_pct")
        end_pct = _number(record, "battery_end_pct")
        energy = _number(record, "energy_used_wh")

        if distance <= 0:
            raise ValueError(f"row {row_number} distance_km must be greater than zero")
        if speed < 0 or elevation < 0 or energy < 0:
            raise ValueError(f"row {row_number} speed, elevation and energy cannot be negative")
        if not (0 <= end_pct <= start_pct <= 100):
            raise ValueError(f"row {row_number} battery percentages must satisfy 0 <= end <= start <= 100")

        features.append(
            {
                "trip_id": trip_id,
                "distance_km": distance,
                "avg_speed_kmh": speed,
                "ambient_temp_c": temperature,
                "elevation_gain_m": elevation,
                "energy_used_wh": energy,
                "consumption_wh_per_km": round(energy / distance, 3),
                "elevation_gain_m_per_km": round(elevation / distance, 3),
                "battery_drop_pct": round(start_pct - end_pct, 3),
                "temperature_deviation_c": round(abs(temperature - 20.0), 3),
            }
        )
    return features
