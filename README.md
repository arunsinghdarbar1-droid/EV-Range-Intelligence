# EV Range Intelligence

A reproducible EV telemetry analytics starter focused on synthetic trip generation, validated feature engineering, and transparent range estimation.

> **Data integrity:** generated records are synthetic, not real vehicle telemetry. The baseline estimator is for experimentation only and must not be used for real charging or safety decisions.

## Planned MVP
- Seeded synthetic trip data for reproducible experiments.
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
1. CSV/JSONL ingestion with schema and timestamp checks.
2. Exploratory analysis and trip visualizations.
3. Compare a transparent baseline with regression models.
4. Evaluate MAE/RMSE using held-out, vehicle-grouped data.
5. Add uncertainty intervals and drift monitoring.

## Limitations
Synthetic data does not establish real-world range accuracy. Vehicle-specific battery capacity, degradation, route, traffic, payload and weather effects require real, consented measurements and independent validation.

## License
MIT
