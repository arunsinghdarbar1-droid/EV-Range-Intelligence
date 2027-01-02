# EV Range Intelligence 🔋

An end-to-end machine-learning application for synthetic electric-vehicle telemetry analysis, estimated driving-range prediction, and unusual-trip detection.

![Python](https://img.shields.io/badge/Python-3.11+-blue)
![ML](https://img.shields.io/badge/ML-scikit--learn-orange)
![Dashboard](https://img.shields.io/badge/UI-Streamlit-red)
![CI](https://github.com/arunsinghdarbar1-droid/EV-Range-Intelligence/actions/workflows/ci.yml/badge.svg)

## Features

- Reproducible synthetic EV telemetry generation with configurable trip count and seed.
- Input validation and feature engineering for speed, temperature, payload, traffic, battery health, and elevation.
- Random Forest regression for estimated driving range.
- Isolation Forest anomaly detection to flag trips for human review.
- Holdout evaluation with MAE, RMSE, R² and anomaly precision/recall/F1 where labels are available.
- Interactive Streamlit dashboard with fleet KPIs, charts, anomaly review, CSV export, and a trip estimator.
- Pytest coverage and GitHub Actions CI.

## Architecture

```text
generate_telemetry.py
        |
        v
build_features.py
        |
        +----------------------------+
        |                            |
        v                            v
train_models.py               Isolation Forest
Random Forest                 anomaly scoring
        |                            |
        +-------------+--------------+
                      v
                 pipeline.py
                      |
                      v
              scored_trips.csv
                      |
                      v
                 app.py
              Streamlit UI
```

## Quick start

Python 3.11 or later is recommended.

```bash
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS/Linux
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
python pipeline.py
streamlit run app.py
```

Optional: generate a custom dataset directly:

```bash
python generate_telemetry.py --trips 5000 --seed 21
python build_features.py
python train_models.py
```

Run automated tests:

```bash
pytest -q
```

## Project structure

```text
.
├── .github/workflows/ci.yml
├── app.py
├── build_features.py
├── generate_telemetry.py
├── pipeline.py
├── train_models.py
├── requirements.txt
├── tests/
│   ├── conftest.py
│   └── test_pipeline.py
├── data/       # generated CSV files (ignored by Git)
└── models/     # trained model files and metrics (ignored by Git)
```

## Model design and leakage prevention

The range target is derived from simulated battery capacity, battery state-of-health, and trip energy consumption. The regressor intentionally uses pre-/context-trip variables such as average speed, ambient temperature, elevation per 100 km, payload, AC use, battery health, and traffic.

It does **not** use realised energy-per-kilometre or post-trip state-of-charge drop as predictors. Those values would reveal information from the completed trip and create target leakage in a prospective range estimate.

The anomaly detector is an Isolation Forest trained on the training split. It flags unusual patterns for review; an anomaly flag is not a diagnosis of battery damage.

## Evaluation

The pipeline writes `models/metrics.json` containing:

| Metric | Meaning |
|---|---|
| MAE | Mean absolute range error in km |
| RMSE | Root mean squared range error in km |
| R² | Explained variance score on the holdout split |
| Precision / Recall / F1 | Anomaly detection metrics against injected synthetic labels |

Metrics are generated at runtime and are deliberately not committed as fixed claims. Results on synthetic data are not evidence of real-world vehicle performance.

## Limitations and responsible use

This project currently uses synthetic telemetry. It is an engineering and ML demonstration, not a battery diagnostic tool and not suitable for safety-critical range decisions. A production-grade model requires validated, consented vehicle data across vehicle models, battery chemistries, routes, seasons, and driving behaviours, plus temporal and external validation.

## Roadmap

- [x] Synthetic telemetry generator
- [x] Feature engineering and input checks
- [x] Range regression and anomaly detection
- [x] Streamlit analytics dashboard
- [x] Automated tests and CI
- [ ] Validate with a real public EV dataset
- [ ] Add explainability and model drift monitoring
- [ ] Add vehicle profiles and charging-cycle history

## License

MIT. See [LICENSE](LICENSE).
