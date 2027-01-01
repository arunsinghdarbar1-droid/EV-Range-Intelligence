"""Generate deterministic, clearly synthetic EV trip telemetry."""

from __future__ import annotations

import random
from typing import Any


def generate_telemetry(
    count: int = 100,
    *,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Return synthetic trip records suitable for feature-pipeline demos.

    Values are simulated for software testing and are not measurements from
    a real vehicle. A fixed seed makes experiments reproducible.
    """
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("count must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")

    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    for index in range(count):
        distance_km = round(rng.uniform(2.0, 80.0), 2)
        avg_speed_kmh = round(rng.uniform(15.0, 95.0), 1)
        temperature_c = round(rng.uniform(-5.0, 42.0), 1)
        elevation_gain_m = round(rng.uniform(0.0, 650.0), 1)
        # Baseline energy use plus transparent synthetic condition effects.
        wh_per_km = (
            145.0
            + max(avg_speed_kmh - 45.0, 0.0) * 0.55
            + abs(temperature_c - 20.0) * 0.9
            + (elevation_gain_m / max(distance_km, 1.0)) * 0.035
            + rng.uniform(-12.0, 12.0)
        )
        energy_used_wh = round(distance_km * wh_per_km, 1)
        battery_start_pct = round(rng.uniform(65.0, 100.0), 1)
        battery_drop_pct = min(energy_used_wh / 600.0, battery_start_pct)
        records.append(
            {
                "trip_id": f"synthetic-{index + 1:04d}",
                "distance_km": distance_km,
                "avg_speed_kmh": avg_speed_kmh,
                "ambient_temp_c": temperature_c,
                "elevation_gain_m": elevation_gain_m,
                "battery_start_pct": battery_start_pct,
                "battery_end_pct": round(battery_start_pct - battery_drop_pct, 1),
                "energy_used_wh": energy_used_wh,
            }
        )
    return records
