# EV Range Intelligence

A reproducible EV telemetry analytics starter focused on synthetic trip generation, validated feature engineering, and transparent range estimation.

> **Data integrity:** generated records are synthetic, not real vehicle telemetry. The baseline estimator is for experimentation only and must not be used for real charging or safety decisions.

## Quick start

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

Load an existing CSV or JSON Lines (JSONL) telemetry file:

```python
from ev_range import build_trip_features, load_trip_records

records = load_trip_records("trips.csv")  # or "trips.jsonl"
features = build_trip_features(records)
print(features[0]["consumption_wh_per_km"])
```

CSV files require the columns `trip_id`, `distance_km`, `avg_speed_kmh`, `ambient_temp_c`, `elevation_gain_m`, `battery_start_pct`, `battery_end_pct`, and `energy_used_wh`. CSV numeric values are converted to floats. JSONL expects one JSON object per non-empty line; values retain their JSON types and are validated by `build_trip_features`.

## Current MVP

- Seeded synthetic trip data for reproducible experiments.
- CSV and JSONL ingestion with clear file/line validation errors.
- Schema and numeric validation (including battery state-of-charge bounds).
- Feature engineering for energy consumption in Wh/km, elevation intensity, and temperature deviation.
- Transparent baseline range calculation from usable battery energy and observed consumption.
- Unit tests and GitHub Actions CI.

## Key concepts

- **Wh/km:** energy consumed per kilometre.
- **Usable battery energy:** battery energy available after applying a chosen reserve.
- **Baseline range:** available energy in Wh divided by consumption in Wh/km.
- **Feature engineering:** transforming raw trip records into validated model inputs.

## Roadmap

1. Exploratory analysis and trip visualizations.
2. Compare a transparent baseline with regression models.
3. Evaluate MAE/RMSE using held-out, vehicle-grouped data.
4. Add uncertainty intervals and drift monitoring.

## Limitations

Synthetic data does not establish real-world range accuracy. Vehicle-specific battery capacity, degradation, route, traffic, payload and weather effects require real, consented measurements and independent validation.

## License

MIT
