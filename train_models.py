"""Train reproducible baseline models for range prediction and anomaly detection."""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TARGET="range_estimate_km"
FEATURES=["distance_km","duration_hr","avg_speed_kmh","ambient_temp_c","elevation_gain_m","payload_kg","ac_on","battery_soh_pct","traffic_encoded","temperature_stress","load_ratio","soc_drop_pct","energy_per_km","elevation_per_100km"]

def train(input_path="data/ev_features.csv", output_dir="models"):
    df=pd.read_csv(input_path)
    required=set(FEATURES+[TARGET])
    if required-set(df.columns): raise ValueError(f"Missing columns: {sorted(required-set(df.columns))}")
    X=df[FEATURES]; y=df[TARGET]
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.2,random_state=42)
    reg=RandomForestRegressor(n_estimators=250,max_depth=12,min_samples_leaf=2,random_state=42,n_jobs=-1)
    reg.fit(X_train,y_train); pred=reg.predict(X_test)
    metrics={"mae_km":float(mean_absolute_error(y_test,pred)),"rmse_km":float(mean_squared_error(y_test,pred)**.5),"r2":float(r2_score(y_test,pred)),"test_rows":int(len(y_test))}
    detector=make_pipeline(StandardScaler(),IsolationForest(contamination=.04,random_state=42,n_estimators=200))
    detector.fit(X)
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    joblib.dump({"model":reg,"features":FEATURES},out/"range_model.joblib")
    joblib.dump({"model":detector,"features":FEATURES},out/"anomaly_model.joblib")
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2))
    print(json.dumps(metrics,indent=2)); return metrics

if __name__=="__main__": train()
