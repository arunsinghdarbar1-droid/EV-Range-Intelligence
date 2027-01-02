"""Run the reproducible EV telemetry-to-model scoring pipeline."""
from pathlib import Path
import joblib
import pandas as pd
from build_features import build_features
from generate_telemetry import generate_telemetry
from train_models import FEATURES, train

def run(trips=2500, seed=42, output_dir="data", model_dir="models"):
    data_dir, models_dir = Path(output_dir), Path(model_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    raw = generate_telemetry(trips, seed)
    raw.to_csv(data_dir / "ev_telemetry.csv", index=False)
    feat = build_features(raw)
    feat.to_csv(data_dir / "ev_features.csv", index=False)
    metrics = train(str(data_dir / "ev_features.csv"), str(models_dir))
    reg = joblib.load(models_dir / "range_model.joblib")["model"]
    detector = joblib.load(models_dir / "anomaly_model.joblib")["model"]
    scored = feat.copy()
    scored["predicted_range_km"] = reg.predict(scored[FEATURES]).round(1)
    scored["anomaly_flag"] = (detector.predict(scored[FEATURES]) == -1).astype(int)
    scored.to_csv(data_dir / "scored_trips.csv", index=False)
    print(f"Pipeline complete: {len(scored):,} trips; {int(scored.anomaly_flag.sum())} flagged for review")
    return metrics

if __name__ == "__main__":
    run()
