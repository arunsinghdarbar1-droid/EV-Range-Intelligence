"""Train leakage-aware EV range and anomaly detection models."""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TARGET = "range_estimate_km"
# Only features available from vehicle and trip context; no post-trip energy/SOC data.
FEATURES = [
    "avg_speed_kmh", "ambient_temp_c", "elevation_per_100km",
    "payload_kg", "ac_on", "battery_soh_pct", "traffic_encoded",
    "temperature_stress", "load_ratio",
]

def train(input_path="data/ev_features.csv", output_dir="models"):
    df = pd.read_csv(input_path)
    required = set(FEATURES + [TARGET])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if len(df) < 30:
        raise ValueError("At least 30 valid trips are required for training")
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    reg = RandomForestRegressor(
        n_estimators=300, max_depth=14, min_samples_leaf=3,
        max_features=0.9, random_state=42, n_jobs=-1
    )
    reg.fit(X_train, y_train)
    pred = reg.predict(X_test)
    metrics = {
        "mae_km": float(mean_absolute_error(y_test, pred)),
        "rmse_km": float(mean_squared_error(y_test, pred) ** 0.5),
        "r2": float(r2_score(y_test, pred)),
        "test_rows": int(len(y_test)),
        "features": FEATURES,
        "target": TARGET,
        "note": "Synthetic-data holdout metrics; not a real-world performance guarantee."
    }
    detector = make_pipeline(
        StandardScaler(),
        IsolationForest(contamination=0.04, random_state=42, n_estimators=250)
    )
    detector.fit(X_train)
    if "is_injected_anomaly" in df.columns:
        labels = df.loc[X_test.index, "is_injected_anomaly"].astype(int)
        flags = (detector.predict(X_test) == -1).astype(int)
        metrics["anomaly_precision"] = float(precision_score(labels, flags, zero_division=0))
        metrics["anomaly_recall"] = float(recall_score(labels, flags, zero_division=0))
        metrics["anomaly_f1"] = float(f1_score(labels, flags, zero_division=0))
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": reg, "features": FEATURES}, out / "range_model.joblib")
    joblib.dump({"model": detector, "features": FEATURES}, out / "anomaly_model.joblib")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return metrics

if __name__ == "__main__":
    train()
