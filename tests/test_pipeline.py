import pandas as pd
import pytest
from generate_telemetry import generate_telemetry
from build_features import build_features
from train_models import FEATURES, train

def test_generator_is_reproducible():
    pd.testing.assert_frame_equal(generate_telemetry(40, 7), generate_telemetry(40, 7))

def test_generator_has_expected_rows_and_columns():
    df = generate_telemetry(50)
    assert len(df) == 50
    assert {"energy_kwh", "battery_soh_pct", "range_estimate_km", "is_injected_anomaly"} <= set(df.columns)

def test_feature_builder_adds_engineered_features():
    df = build_features(generate_telemetry(60))
    assert {"energy_per_km", "temperature_stress", "traffic_encoded", "estimated_range_km"} <= set(df.columns)
    assert df.energy_per_km.gt(0).all()

def test_missing_columns_fail_fast():
    with pytest.raises(ValueError, match="Missing required columns"):
        build_features(pd.DataFrame({"distance_km": [10]}))

def test_invalid_distance_fails():
    df = generate_telemetry(25)
    df.loc[0, "distance_km"] = 0
    with pytest.raises(ValueError, match="must be positive"):
        build_features(df)

def test_training_uses_only_pre_prediction_features(tmp_path):
    raw = build_features(generate_telemetry(120, 11))
    raw.to_csv(tmp_path / "features.csv", index=False)
    metrics = train(str(tmp_path / "features.csv"), str(tmp_path / "models"))
    assert set(metrics["features"]) == set(FEATURES)
    assert "energy_per_km" not in metrics["features"]
    assert (tmp_path / "models" / "range_model.joblib").exists()
    assert (tmp_path / "models" / "metrics.json").exists()
