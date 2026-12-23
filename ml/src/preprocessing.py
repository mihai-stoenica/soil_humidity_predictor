"""Data loading, cleaning, hourly resampling, cycle segmentation, and feature engineering.

Implements Phase 2 of `ml_watering_prediction_plan.md`:
- Deduplication, monotonic sorting, and rolling median spike suppression (window=3)
- Uniform 1h resampling with short-gap interpolation (<=2h) and long-gap splitting (>2h)
- Nearest-hour weather join (`merge_asof`, tolerance=1h, ffill<=3h)
- Dry-down cycle segmentation at logged WateringEvents AND unlogged jumps (>= +10%)
- Soak-in discard (starts each dry-down cycle at post-watering peak within 0-2h)
- 9 forecast-compatible features with zero future leakage
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ml.config import (
    FEATURE_COLUMNS,
    GROUP_COLUMN,
    MAX_INTERP_GAP_HOURS,
    RESAMPLE_FREQ,
    ROLLING_MEDIAN_WINDOW,
    SOAK_IN_SEARCH_WINDOW_HOURS,
    TARGET_COLUMN,
    UNLOGGED_WATERING_JUMP_PCT,
    WEATHER_FFILL_LIMIT_HOURS,
    WEATHER_JOIN_TOLERANCE_HOURS,
)


def _read_table(data_dir: Path, name: str) -> pd.DataFrame:
    parquet_path = data_dir / f"{name}.parquet"
    csv_path = data_dir / f"{name}.csv"
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)
    if csv_path.exists():
        return pd.read_csv(csv_path)
    raise FileNotFoundError(f"Missing table '{name}' (.csv or .parquet) in {data_dir}")


def load_tables(data_dir: Path) -> dict[str, pd.DataFrame]:
    """Load the 5 backend tables and parse timestamp columns."""
    tables = {name: _read_table(data_dir, name) for name in ("device", "preset", "record", "watering_event", "weather")}
    for name, col in (("device", "last_seen"), ("record", "timestamp"), ("watering_event", "timestamp"), ("weather", "timestamp")):
        if col in tables[name].columns:
            tables[name][col] = pd.to_datetime(tables[name][col], errors="coerce")
    return tables


def clean_and_resample_device(device_records: pd.DataFrame) -> pd.DataFrame:
    """Clean raw readings for a single device and resample onto a uniform 1h grid.

    - Drops duplicate timestamps and sorts monotonically.
    - Applies a 3-sample centered rolling median to suppress single-sample spikes
      without flattening genuine watering step jumps.
    - Linearly interpolates gaps <= MAX_INTERP_GAP_HOURS.
    - Splits continuous `segment_id` whenever a gap > MAX_INTERP_GAP_HOURS occurs.
    """
    if device_records.empty:
        return pd.DataFrame()

    df = (
        device_records.dropna(subset=["timestamp", "humidity"])
        .sort_values("timestamp")
        .drop_duplicates(subset=["timestamp"], keep="last")
        .copy()
    )
    device_id = int(df["device_id"].iloc[0])

    # Rolling median spike filter on raw readings before hourly aggregation
    for col in ("humidity", "temperature", "light_level"):
        if col in df.columns:
            df[col] = (
                df[col]
                .rolling(window=ROLLING_MEDIAN_WINDOW, center=True, min_periods=1)
                .median()
            )

    # Resample to uniform 1h grid
    hourly = (
        df.set_index("timestamp")[["humidity", "temperature", "light_level"]]
        .resample(RESAMPLE_FREQ)
        .mean()
    )

    # Track contiguous missing runs so we only interpolate short gaps (<= 2h)
    is_missing = hourly["humidity"].isna()
    missing_run_id = (is_missing != is_missing.shift(1)).cumsum()
    missing_run_len = is_missing.groupby(missing_run_id).transform("sum")
    long_gap_mask = is_missing & (missing_run_len > MAX_INTERP_GAP_HOURS)

    # Interpolate everything first, then wipe out long gaps so they remain NaN
    hourly_interp = hourly.interpolate(method="linear", limit_area="inside")
    hourly_interp.loc[long_gap_mask, :] = np.nan

    # Assign continuous segment_id separated by long gaps
    valid = hourly_interp["humidity"].notna()
    segment_id = (valid & (~valid.shift(1, fill_value=False))).cumsum()

    result = hourly_interp.loc[valid].copy()
    result["segment_id"] = segment_id.loc[valid].astype(int)
    result["device_id"] = device_id
    result = result.reset_index().rename(columns={"timestamp": "timestamp"})
    return result


def join_weather(
    hourly_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    location_id: int,
) -> pd.DataFrame:
    """Nearest-hour join (`merge_asof`, tolerance=1h) with <=3h forward-fill."""
    w_loc = (
        weather_df.loc[weather_df["location_id"] == location_id, ["timestamp", "temperature", "relative_humidity", "cloud_cover"]]
        .dropna(subset=["timestamp"])
        .sort_values("timestamp")
        .drop_duplicates(subset=["timestamp"], keep="last")
        .rename(
            columns={
                "temperature": "outdoor_temp",
                "relative_humidity": "outdoor_rel_humidity",
                "cloud_cover": "outdoor_cloud_cover",
            }
        )
    )

    merged = pd.merge_asof(
        hourly_df.sort_values("timestamp"),
        w_loc,
        on="timestamp",
        direction="nearest",
        tolerance=pd.Timedelta(hours=WEATHER_JOIN_TOLERANCE_HOURS),
    )

    for col in ("outdoor_temp", "outdoor_rel_humidity", "outdoor_cloud_cover"):
        merged[col] = merged[col].ffill(limit=WEATHER_FFILL_LIMIT_HOURS)

    return merged


def segment_dry_down_cycles(
    hourly_df: pd.DataFrame,
    device_waterings: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a device's hourly series into dry-down cycles and compute delta_humidity.

    Cycle boundaries are triggered by:
      1. Logged WateringEvents
      2. Unlogged humidity jumps >= UNLOGGED_WATERING_JUMP_PCT between consecutive hours
      3. New continuous segment_id (after a >2h sensor outage)

    For watering-triggered boundaries, the soak-in phase (0..2h) is discarded so each
    cycle starts cleanly at its post-watering peak humidity.
    """
    if hourly_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    df = hourly_df.sort_values("timestamp").reset_index(drop=True).copy()
    device_id = int(df["device_id"].iloc[0])

    # Identify unlogged jumps within continuous segments
    same_seg = df["segment_id"] == df["segment_id"].shift(1)
    step_jump = (df["humidity"] - df["humidity"].shift(1)).where(same_seg, 0.0)
    unlogged_jump_idx = set(df.index[step_jump >= UNLOGGED_WATERING_JUMP_PCT].tolist())

    # Map each logged WateringEvent to the first hourly bucket >= event timestamp
    logged_watering_idx: set[int] = set()
    if not device_waterings.empty:
        ts_values = df["timestamp"].to_numpy()
        for w_ts in device_waterings["timestamp"].dropna().sort_values():
            pos = int(np.searchsorted(ts_values, np.datetime64(w_ts), side="left"))
            if 0 <= pos < len(df):
                # Only attach if within 2h of an actual hourly bucket
                if (df["timestamp"].iloc[pos] - w_ts) <= pd.Timedelta(hours=2):
                    logged_watering_idx.add(pos)

    # Deduplicate boundaries that refer to the same watering (within 2 hours)
    watering_starts = sorted(logged_watering_idx | unlogged_jump_idx)
    merged_watering_starts: list[int] = []
    for idx in watering_starts:
        if not merged_watering_starts or (idx - merged_watering_starts[-1]) > SOAK_IN_SEARCH_WINDOW_HOURS:
            merged_watering_starts.append(idx)

    # Segment boundaries from long outages (>2h gaps)
    seg_starts = df.index[df["segment_id"] != df["segment_id"].shift(1)].tolist()
    all_boundaries = sorted(set(seg_starts) | set(merged_watering_starts))
    watering_boundary_set = set(merged_watering_starts)

    cycle_frames: list[pd.DataFrame] = []
    summary_rows: list[dict] = []
    cycle_counter = 0

    for b_i, start_idx in enumerate(all_boundaries):
        end_idx = all_boundaries[b_i + 1] if (b_i + 1) < len(all_boundaries) else len(df)
        if end_idx - start_idx < 3:
            continue

        is_watering_start = start_idx in watering_boundary_set
        pre_watering_hum = float(df["humidity"].iloc[start_idx - 1]) if (is_watering_start and start_idx > 0) else np.nan

        # Discard soak-in phase: start at peak humidity within [start_idx, start_idx + 2h]
        if is_watering_start:
            search_end = min(end_idx, start_idx + SOAK_IN_SEARCH_WINDOW_HOURS + 1)
            peak_pos = int(df["humidity"].iloc[start_idx:search_end].idxmax())
        else:
            peak_pos = start_idx

        seg = df.iloc[peak_pos:end_idx].copy()
        if len(seg) < 2:
            continue

        cycle_counter += 1
        cycle_id = f"dev{device_id}_c{cycle_counter:03d}"
        seg[GROUP_COLUMN] = cycle_id
        seg["hours_since_watering"] = np.arange(len(seg), dtype=float)

        # Target: next-hour humidity change, clipped <= 0 to remove minor upward sensor noise
        raw_delta = seg["humidity"].shift(-1) - seg["humidity"]
        seg["delta_humidity_raw"] = raw_delta
        seg[TARGET_COLUMN] = np.minimum(raw_delta, 0.0)

        # Drop final row of cycle (no t+1 target inside this cycle)
        seg = seg.iloc[:-1].copy()
        if seg.empty:
            continue

        cycle_frames.append(seg)
        summary_rows.append(
            {
                "device_id": device_id,
                GROUP_COLUMN: cycle_id,
                "start_time": seg["timestamp"].iloc[0],
                "end_time": seg["timestamp"].iloc[-1],
                "duration_hours": len(seg),
                "start_humidity": float(seg["humidity"].iloc[0]),
                "end_humidity": float(seg["humidity"].iloc[-1]),
                "pre_watering_humidity": pre_watering_hum,
                "triggered_by_watering": is_watering_start,
                "mean_delta_humidity": float(seg[TARGET_COLUMN].mean()),
            }
        )

    if not cycle_frames:
        return pd.DataFrame(), pd.DataFrame()

    return pd.concat(cycle_frames, ignore_index=True), pd.DataFrame(summary_rows)


def add_forecast_features(device_hourly: pd.DataFrame, cycle_df: pd.DataFrame) -> pd.DataFrame:
    """Compute the 9 forecast-compatible features without any future leakage."""
    if cycle_df.empty:
        return cycle_df

    # Causal indoor temperature estimate: trailing 24h rolling mean on the device's hourly series
    hist = device_hourly.sort_values("timestamp").copy()
    hist["indoor_temp_est"] = (
        hist["temperature"]
        .rolling(window=24, min_periods=1)
        .mean()
    )

    # Causal indoor light estimate: trailing 7d same-hour mean, scaled by cloud cover
    hist["hour"] = hist["timestamp"].dt.hour
    hist["base_light_profile"] = (
        hist.groupby("hour")["light_level"]
        .transform(lambda s: s.rolling(window=7, min_periods=1).mean())
    )
    cloud_scale = 1.0 - 0.5 * (hist["outdoor_cloud_cover"].fillna(50.0) / 100.0)
    hist["indoor_light_est"] = hist["base_light_profile"] * cloud_scale

    feat_lookup = hist[["timestamp", "indoor_temp_est", "indoor_light_est"]]
    out = cycle_df.merge(feat_lookup, on="timestamp", how="left")

    out["humidity_current"] = out["humidity"].astype(float)
    hour = out["timestamp"].dt.hour.to_numpy(dtype=float)
    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)

    # Drop any rows where weather join was completely missing (>3h weather outage)
    out = out.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN]).reset_index(drop=True)
    return out


def prepare_dataset(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the full Phase 2 preprocessing pipeline over all devices in `data_dir`."""
    tables = load_tables(data_dir)
    devices = tables["device"]
    records = tables["record"]
    waterings = tables["watering_event"]
    weather = tables["weather"]

    all_modeling: list[pd.DataFrame] = []
    all_summaries: list[pd.DataFrame] = []

    for _, dev_row in devices.iterrows():
        dev_id = int(dev_row["id"])
        loc_id = int(dev_row["location_id"])

        dev_rec = records.loc[records["device_id"] == dev_id]
        dev_wat = waterings.loc[waterings["device_id"] == dev_id]

        hourly = clean_and_resample_device(dev_rec)
        if hourly.empty:
            continue

        hourly = join_weather(hourly, weather, location_id=loc_id)
        cycles, summary = segment_dry_down_cycles(hourly, dev_wat)
        if cycles.empty:
            continue

        featured = add_forecast_features(hourly, cycles)
        all_modeling.append(featured)
        all_summaries.append(summary)

    modeling_df = pd.concat(all_modeling, ignore_index=True) if all_modeling else pd.DataFrame()
    summary_df = pd.concat(all_summaries, ignore_index=True) if all_summaries else pd.DataFrame()
    return modeling_df, summary_df
