"""Input validation and trip-level feature engineering."""
from collections.abc import Mapping
import math


def _num(row, key, index):
    value = row[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"row {index}: {key} must be a finite number")
    return float(value)


def build_trip_features(records):
    required = ("trip_id", "distance_km", "avg_speed_kmh", "ambient_temp_c", "elevation_gain_m",
                "battery_start_pct", "battery_end_pct", "energy_used_wh")
    output, seen = [], set()
    for i, row in enumerate(records, 1):
        if not isinstance(row, Mapping):
            raise ValueError(f"row {i}: each trip must be a mapping")
        missing = [key for key in required if key not in row]
        if missing:
            raise ValueError(f"row {i}: missing fields: {', '.join(missing)}")
        trip_id = row["trip_id"]
        if not isinstance(trip_id, str) or not trip_id.strip():
            raise ValueError(f"row {i}: trip_id must be a non-empty string")
        if trip_id in seen:
            raise ValueError(f"duplicate trip_id: {trip_id}")
        seen.add(trip_id)
        distance, speed = _num(row, "distance_km", i), _num(row, "avg_speed_kmh", i)
        temp, elevation = _num(row, "ambient_temp_c", i), _num(row, "elevation_gain_m", i)
        start, end = _num(row, "battery_start_pct", i), _num(row, "battery_end_pct", i)
        energy = _num(row, "energy_used_wh", i)
        if distance <= 0:
            raise ValueError(f"row {i}: distance_km must be greater than zero")
        if min(speed, elevation, energy) < 0:
            raise ValueError(f"row {i}: speed, elevation and energy cannot be negative")
        if not 0 <= end <= start <= 100:
            raise ValueError(f"row {i}: battery percentages must satisfy 0 <= end <= start <= 100")
        output.append({"trip_id": trip_id, "distance_km": distance, "avg_speed_kmh": speed,
                       "ambient_temp_c": temp, "elevation_gain_m": elevation, "energy_used_wh": energy,
                       "consumption_wh_per_km": round(energy / distance, 3),
                       "elevation_gain_m_per_km": round(elevation / distance, 3),
                       "battery_drop_pct": round(start - end, 3),
                       "temperature_deviation_c": round(abs(temp - 20), 3)})
    return output
