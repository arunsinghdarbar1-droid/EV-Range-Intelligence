"""Interactive dashboard for EV range and battery telemetry analytics."""
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from build_features import build_features
from generate_telemetry import generate_telemetry
from train_models import FEATURES

st.set_page_config(page_title="EV Range Intelligence",page_icon="🔋",layout="wide")
st.title("EV Range Intelligence")
st.caption("Telemetry analytics • range estimation • anomaly monitoring")
data_path=Path("data/scored_trips.csv")
if not data_path.exists():
    st.info("No scored telemetry found. Generate a demo dataset and run the pipeline first.")
    if st.button("Generate demo analytics"):
        from pipeline import run
        with st.spinner("Generating telemetry and training models..."): run()
        st.rerun()
    st.stop()
df=pd.read_csv(data_path)
c1,c2,c3,c4=st.columns(4)
c1.metric("Trips analysed",f"{len(df):,}")
c2.metric("Mean range",f"{df.predicted_range_km.mean():.1f} km")
c3.metric("Mean efficiency",f"{df.energy_efficiency_kwh_100km.mean():.1f} kWh/100 km")
c4.metric("Anomalies",f"{int(df.anomaly_flag.sum())}")
st.subheader("Trip telemetry")
st.line_chart(df[["energy_efficiency_kwh_100km","predicted_range_km"]].reset_index(drop=True))
left,right=st.columns(2)
with left:
    st.subheader("Range by battery health")
    st.scatter_chart(df,x="battery_soh_pct",y="predicted_range_km",color="traffic")
with right:
    st.subheader("Energy use by temperature")
    st.scatter_chart(df,x="ambient_temp_c",y="energy_efficiency_kwh_100km",color="traffic")
st.subheader("Anomaly review")
st.dataframe(df[df.anomaly_flag==1].sort_values("energy_efficiency_kwh_100km",ascending=False).head(100),use_container_width=True)
st.download_button("Download scored telemetry CSV",df.to_csv(index=False).encode(), "ev_scored_trips.csv","text/csv")
st.subheader("Estimate a trip")
with st.form("trip_estimator"):
    a,b,c=st.columns(3)
    distance=a.number_input("Distance (km)",1.0,500.0,50.0)
    speed=b.number_input("Average speed (km/h)",5.0,150.0,45.0)
    temp=c.number_input("Ambient temperature (°C)",-10.0,55.0,25.0)
    d,e,f=st.columns(3)
    soh=d.slider("Battery SOH (%)",60,100,92)
    payload=e.number_input("Payload (kg)",0.0,500.0,100.0)
    ac=f.checkbox("AC enabled",True)
    go=st.form_submit_button("Estimate range")
if go:
    model=joblib.load("models/range_model.joblib")["model"]
    sample=pd.DataFrame([{"distance_km":distance,"duration_hr":distance/speed,"avg_speed_kmh":speed,"ambient_temp_c":temp,"elevation_gain_m":0,"payload_kg":payload,"ac_on":int(ac),"battery_soh_pct":soh,"traffic_encoded":1,"temperature_stress":abs(temp-22),"load_ratio":payload/400,"soc_drop_pct":distance*.18,"energy_per_km":.18,"elevation_per_100km":0}])[FEATURES]
    st.success(f"Estimated remaining range: {model.predict(sample)[0]:.1f} km")
