"""Run synthetic telemetry, feature engineering, model training and scoring."""
from pathlib import Path
import joblib
import pandas as pd
from build_features import build_features
from generate_telemetry import generate_telemetry
from train_models import FEATURES, train

def run(trips=2500, seed=42, output_dir="data"):
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    raw=generate_telemetry(trips,seed); raw.to_csv(out/"ev_telemetry.csv",index=False)
    feat=build_features(raw); feat.to_csv(out/"ev_features.csv",index=False)
    metrics=train(str(out/"ev_features.csv"))
    reg=joblib.load("models/range_model.joblib")["model"]
    detector=joblib.load("models/anomaly_model.joblib")["model"]
    scored=feat.copy()
    scored["predicted_range_km"]=reg.predict(scored[FEATURES]).round(1)
    scored["anomaly_flag"]=(detector.predict(scored[FEATURES])==-1).astype(int)
    scored.to_csv(out/"scored_trips.csv",index=False)
    print(f"Pipeline complete: {len(scored)} trips; flagged {int(scored.anomaly_flag.sum())} anomalies")
    return metrics

if __name__=="__main__": run()
