"""Generate realistic synthetic electric-vehicle telemetry for the demo pipeline."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def generate_telemetry(n_trips: int = 2500, seed: int = 42) -> pd.DataFrame:
    if n_trips < 20:
        raise ValueError("n_trips must be at least 20")
    rng = np.random.default_rng(seed)
    distance = rng.uniform(2, 160, n_trips)
    duration = distance / rng.uniform(18, 72, n_trips)
    ambient = rng.normal(27, 9, n_trips).clip(-5, 48)
    speed = (distance / duration).clip(8, 130)
    elevation = rng.normal(0, 110, n_trips)
    payload = rng.uniform(0, 380, n_trips)
    ac = rng.binomial(1, 0.58, n_trips)
    traffic = rng.choice(["low", "medium", "high"], n_trips, p=[.3, .48, .22])
    traffic_factor = pd.Series(traffic).map({"low": 1.0, "medium": 1.13, "high": 1.31}).to_numpy()
    temp_factor = 1 + np.maximum(np.abs(ambient - 23) - 7, 0) * .006
    energy = distance * (.145 + (speed - 45).clip(min=0) * .0008) * temp_factor
    energy *= traffic_factor * (1 + ac * .09) * (1 + payload / 2200)
    energy += np.maximum(elevation, 0) * .00018 + rng.normal(0, 0.7, n_trips)
    energy = energy.clip(.4)
    start_soc = rng.uniform(55, 100, n_trips)
    battery_kwh = 45.0
    end_soc = (start_soc - energy / battery_kwh * 100).clip(2, 100)
    soh = rng.normal(94, 4, n_trips).clip(72, 100)
    # Inject a small, labelled set of sensor/consumption anomalies for evaluation.
    anomaly = rng.binomial(1, .035, n_trips)
    energy = np.where(anomaly == 1, energy * rng.uniform(1.7, 2.4, n_trips), energy)
    return pd.DataFrame({
        "trip_id": [f"TRIP-{i:05d}" for i in range(1, n_trips + 1)],
        "distance_km": distance.round(2), "duration_hr": duration.round(3),
        "avg_speed_kmh": speed.round(2), "ambient_temp_c": ambient.round(1),
        "elevation_gain_m": elevation.round(1), "payload_kg": payload.round(1),
        "ac_on": ac, "traffic": traffic, "battery_soh_pct": soh.round(2),
        "start_soc_pct": start_soc.round(2), "end_soc_pct": end_soc.round(2),
        "energy_kwh": energy.round(3), "energy_efficiency_kwh_100km": (energy / distance * 100).round(2),
        "range_estimate_km": (battery_kwh * soh / 100 / (energy / distance)).round(1),
        "is_injected_anomaly": anomaly
    })

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trips", type=int, default=2500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", default="data/ev_telemetry.csv")
    a = p.parse_args()
    out = Path(a.output); out.parent.mkdir(parents=True, exist_ok=True)
    df = generate_telemetry(a.trips, a.seed)
    df.to_csv(out, index=False)
    print(f"Saved {len(df):,} trips to {out}")

if __name__ == "__main__":
    main()
