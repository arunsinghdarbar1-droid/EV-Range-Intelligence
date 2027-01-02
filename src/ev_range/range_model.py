"""Transparent baseline range estimate; not a calibrated vehicle model."""
import math


def estimate_range_km(*, usable_battery_kwh, consumption_wh_per_km, reserve_pct=10.0):
    values = (usable_battery_kwh, consumption_wh_per_km, reserve_pct)
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in values):
        raise ValueError("inputs must be numeric")
    if not all(math.isfinite(float(v)) for v in values):
        raise ValueError("inputs must be finite")
    if usable_battery_kwh <= 0 or consumption_wh_per_km <= 0:
        raise ValueError("battery energy and consumption must be greater than zero")
    if not 0 <= reserve_pct < 100:
        raise ValueError("reserve_pct must be in [0, 100)")

    available_wh = usable_battery_kwh * 1000 * (1 - reserve_pct / 100)
    estimated_range = available_wh / consumption_wh_per_km
    if not math.isfinite(estimated_range):
        raise ValueError("estimated range is outside the supported numeric range")
    return round(estimated_range, 2)
