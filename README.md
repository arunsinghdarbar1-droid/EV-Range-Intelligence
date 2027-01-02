# EV Range Intelligence

An end-to-end machine-learning project for analysing electric-vehicle trip telemetry, estimating driving range, and flagging unusual energy-consumption patterns.

> **Project status:** MVP implementation. The repository includes synthetic-data generation, feature engineering, supervised range prediction, unsupervised anomaly detection, a Streamlit dashboard, automated tests, and GitHub Actions CI.

## What it does

- Generates reproducible, realistic synthetic EV trip telemetry.
- Engineers driving, battery, temperature, payload, traffic, and energy features.
- Predicts estimated driving range with a Random Forest regressor.
- Detects unusual trips with a scaled Isolation Forest model.
- Reports MAE, RMSE, and R² on a held-out test split.
- Provides an interactive dashboard and downloadable scored trip data.

## Architecture

```text
Synthetic EV telemetry
        |
        v
 Feature engineering
        |
        +----------------------+
        |                      |
        v                      v
 Range prediction       Anomaly detection
 Random Forest          Isolation Forest
        |                      |
        +-----------+----------+
                    v
          Scored trip dataset
                    |
                    v
           Streamlit dashboard
```

## Repository structure

```text
.
├── .github/workflows/ci.yml
├── app.py
├── build_features.py
├── generate_telemetry.py
├── pipeline.py
├── train_models.py
├── requirements.txt
├── tests/test_pipeline.py
├── data/                 # generated CSVs (git-ignored)
└── models/               # trained models and metrics (git-ignored)
```

## Quick start

Python 3.11+ is recommended.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
python generate_telemetry.py --trips 2500 --seed 42
python build_features.py
python train_models.py
python pipeline.py
streamlit run app.py
```

The pipeline creates `data/ev_telemetry.csv`, `data/ev_features.csv`, and `data/scored_trips.csv`, plus model files and evaluation metrics in `models/`.

## Test

```bash
pytest -q
```

GitHub Actions runs the tests and the full pipeline on pushes and pull requests targeting `main`.

## Model details

### Range estimation
A Random Forest regressor learns the relationship between trip conditions, battery state, and estimated range. The dataset is split into training and test partitions using a fixed random seed. The evaluation reports:

- **MAE:** average absolute range error, in kilometres.
- **RMSE:** square-root mean squared error, in kilometres.
- **R²:** proportion of target variance explained by the model.

### Anomaly detection
An Isolation Forest identifies trips with unusual feature patterns. Its output is a review signal, not proof of a battery fault. The synthetic generator includes a small labelled set of injected high-consumption trips for demonstration and evaluation.

## Data and limitations

This repository uses **synthetic data**. It is suitable for software demonstrations and experimentation, not for diagnosing real batteries or making safety-critical range claims. A production system should be trained and validated on consented, real vehicle telemetry across vehicle models, battery chemistries, routes, seasons, and driving conditions. The range target is derived from the simulated battery capacity and trip energy; it is not an independent real-world measurement.

## Next improvements

- Validate against a public or consented real-world EV dataset.
- Add temporal validation and model calibration.
- Compare tree models with gradient boosting.
- Add drift monitoring and explainability with feature importance/SHAP.
- Add vehicle-specific battery capacity and charging-cycle history.

## License

MIT (add a LICENSE file before distributing the project under this license).
