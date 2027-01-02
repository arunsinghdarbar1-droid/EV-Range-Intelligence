"""Interactive Streamlit dashboard for EV telemetry analytics."""
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from train_models import FEATURES
from pipeline import run

st.set_page_config(page_title="EV Range Intelligence", page_icon="🔋", layout="wide")
st.title("🔋 EV Range Intelligence")
st.caption("Machine-learning telemetry analytics • range estimation • anomaly review")
data_path = Path("data/scored_trips.csv")
metrics_path = Path("models/metrics.json")

with st.sidebar:
    st.header("Data controls")
    trips = st.slider("Synthetic trips", 500, 10000, 2500, 500)
    if st.button("Regenerate and retrain", type="primary"):
        with st.spinner("Generating data and training models..."):
            run(trips=trips)
        st.rerun()

if not data_path.exists():
    st.info("No scored dataset found. Use the sidebar to generate the demo dataset.")
    st.stop()

df = pd.read_csv(data_path)
required = {"predicted_range_km", "energy_efficiency_kwh_100km", "anomaly_flag", "battery_soh_pct", "traffic", "ambient_temp_c"}
missing = required - set(df.columns)
if missing:
    st.error(f"Scored dataset is incomplete: {', '.join(sorted(missing))}. Regenerate it.")
    st.stop()

st.subheader("Fleet overview")
a, b, c, d = st.columns(4)
a.metric("Trips analysed", f"{len(df):,}")
b.metric("Average predicted range", f"{df.predicted_range_km.mean():.1f} km")
c.metric("Average energy use", f"{df.energy_efficiency_kwh_100km.mean():.1f} kWh/100 km")
d.metric("Trips flagged", f"{int(df.anomaly_flag.sum()):,}")

left, right = st.columns(2)
with left:
    st.subheader("Range vs battery health")
    st.scatter_chart(df, x="battery_soh_pct", y="predicted_range_km", color="traffic")
with right:
    st.subheader("Energy efficiency vs temperature")
    st.scatter_chart(df, x="ambient_temp_c", y="energy_efficiency_kwh_100km", color="traffic")

st.subheader("Model evaluation")
if metrics_path.exists():
    import json
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    x, y, z = st.columns(3)
    x.metric("MAE", f"{metrics['mae_km']:.2f} km")
    y.metric("RMSE", f"{metrics['rmse_km']:.2f} km")
    z.metric("R²", f"{metrics['r2']:.3f}")
    st.caption("Evaluation uses a held-out split of synthetic data; results do not establish real-world accuracy.")
else:
    st.warning("Metrics file missing. Retrain the model.")

st.subheader("Anomaly review")
anomalies = df[df.anomaly_flag == 1].sort_values("energy_efficiency_kwh_100km", ascending=False)
st.dataframe(anomalies.head(100), use_container_width=True)
st.download_button("Download scored telemetry", df.to_csv(index=False).encode("utf-8"), "ev_scored_trips.csv", "text/csv")

st.subheader("Estimate a trip")
with st.form("trip_estimator"):
    col1, col2, col3 = st.columns(3)
    speed = col1.number_input("Average speed (km/h)", 5.0, 150.0, 45.0)
    temperature = col2.number_input("Temperature (°C)", -10.0, 55.0, 25.0)
    elevation = col3.number_input("Elevation gain per 100 km (m)", 0.0, 5000.0, 100.0)
    col4, col5, col6 = st.columns(3)
    soh = col4.slider("Battery health (SOH %)", 60, 100, 92)
    payload = col5.number_input("Payload (kg)", 0.0, 500.0, 100.0)
    ac = col6.checkbox("Air conditioning enabled", True)
    traffic = st.selectbox("Traffic", ["low", "medium", "high"], index=1)
    submitted = st.form_submit_button("Predict estimated range")
if submitted:
    model_path = Path("models/range_model.joblib")
    if not model_path.exists():
        st.error("Model not found. Regenerate and retrain the dataset first.")
    else:
        model = joblib.load(model_path)["model"]
        sample = pd.DataFrame([{
            "avg_speed_kmh": speed, "ambient_temp_c": temperature,
            "elevation_per_100km": elevation, "payload_kg": payload,
            "ac_on": int(ac), "battery_soh_pct": soh,
            "traffic_encoded": {"low": 0, "medium": 1, "high": 2}[traffic],
            "temperature_stress": abs(temperature - 22), "load_ratio": payload / 400,
        }])[FEATURES]
        estimate = float(model.predict(sample)[0])
        st.success(f"Estimated range: {estimate:.1f} km")
