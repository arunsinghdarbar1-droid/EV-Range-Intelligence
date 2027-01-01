"""EV telemetry analytics and range-estimation primitives."""

from .features import build_trip_features
from .telemetry import generate_telemetry

__all__ = ["build_trip_features", "generate_telemetry"]
