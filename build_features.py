"""Validated feature engineering for EV trip telemetry."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

REQUIRED = {"distance_km","duration_hr","avg_speed_kmh","ambient_temp_c","elevation_gain_m","payload_kg","ac_on","traffic","battery_soh_pct","energy_kwh","start_soc_pct","end_soc_pct"}

def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    df = frame.copy()
    numeric = list(REQUIRED - {"traffic"})
    if df[numeric].isna().any().any():
        raise ValueError("Numeric telemetry contains missing values")
    if (df[["distance_km","duration_hr","energy_kwh"]] <= 0).any().any():
        raise ValueError("Distance, duration and energy must be positive")
    df["speed_deviation_kmh"] = df["avg_speed_kmh"] - df["distance_km"] / df["duration_hr"]
    df["temperature_stress"] = (df["ambient_temp_c"] - 22).abs()
    df["load_ratio"] = df["payload_kg"] / 400
    df["soc_drop_pct"] = df["start_soc_pct"] - df["end_soc_pct"]
    df["energy_per_km"] = df["energy_kwh"] / df["distance_km"]
    df["elevation_per_100km"] = df["elevation_gain_m"] / df["distance_km"] * 100
    df["traffic_encoded"] = df["traffic"].map({"low":0,"medium":1,"high":2})
    if df["traffic_encoded"].isna().any():
        raise ValueError("traffic must be low, medium, or high")
    df["estimated_range_km"] = (45 * df["battery_soh_pct"] / 100) / df["energy_per_km"]
    return df.replace([np.inf,-np.inf], np.nan).dropna().reset_index(drop=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",default="data/ev_telemetry.csv")
    p.add_argument("--output",default="data/ev_features.csv")
    a=p.parse_args()
    df=build_features(pd.read_csv(a.input))
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(out,index=False)
    print(f"Built {len(df):,} feature rows -> {out}")

if __name__=="__main__": main()
