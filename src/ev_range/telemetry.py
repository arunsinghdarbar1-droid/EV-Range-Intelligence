"""Seeded synthetic EV trip telemetry for repeatable experiments."""
import random

def generate_telemetry(count: int = 100, *, seed: int = 42) -> list[dict]:
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("count must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    rng = random.Random(seed)
    rows = []
    for i in range(count):
        distance = round(rng.uniform(2, 80), 2)
        speed = round(rng.uniform(15, 95), 1)
        temp = round(rng.uniform(-5, 42), 1)
        elevation = round(rng.uniform(0, 650), 1)
        wh_km = 145 + max(speed - 45, 0) * .55 + abs(temp - 20) * .9 + elevation / distance * .035 + rng.uniform(-12, 12)
        energy = round(distance * wh_km, 1)
        start = round(rng.uniform(65, 100), 1)
        end = round(max(0, start - energy / 600), 1)
        rows.append({"trip_id": f"synthetic-{i+1:04d}", "distance_km": distance, "avg_speed_kmh": speed,
                     "ambient_temp_c": temp, "elevation_gain_m": elevation, "battery_start_pct": start,
                     "battery_end_pct": end, "energy_used_wh": energy})
    return rows
