"""Shared configuration, schema constants, and defaults for the ML pipeline."""

from pathlib import Path

ML_ROOT = Path(__file__).resolve().parent
DATA_DIR = ML_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
SYNTHETIC_DATA_DIR = DATA_DIR / "synthetic"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = ML_ROOT / "artifacts"
NOTEBOOKS_DIR = ML_ROOT / "notebooks"

# Exact feature order expected by the global drying-rate model and ONNX runtime
FEATURE_COLUMNS: list[str] = [
    "humidity_current",
    "hours_since_watering",
    "indoor_temp_est",
    "indoor_light_est",
    "outdoor_temp",
    "outdoor_rel_humidity",
    "outdoor_cloud_cover",
    "hour_sin",
    "hour_cos",
]

TARGET_COLUMN: str = "delta_humidity"
GROUP_COLUMN: str = "cycle_id"

# Preprocessing & segmentation thresholds
RESAMPLE_FREQ: str = "1h"
MAX_INTERP_GAP_HOURS: int = 2
ROLLING_MEDIAN_WINDOW: int = 3
WEATHER_JOIN_TOLERANCE_HOURS: int = 1
WEATHER_FFILL_LIMIT_HOURS: int = 3
UNLOGGED_WATERING_JUMP_PCT: float = 10.0
SOAK_IN_SEARCH_WINDOW_HOURS: int = 2

# Per-device personalization shrinkage defaults (Phase 4.3)
DEFAULT_WATERING_THRESHOLD: float = 30.0
THRESHOLD_SHRINKAGE_K: float = 3.0
DRY_SPEED_SHRINKAGE_K: float = 3.0
DRY_SPEED_MIN: float = 0.3
DRY_SPEED_MAX: float = 3.0

# Forecast rollout horizon
FORECAST_HORIZON_HOURS: int = 72
