"""Physics-informed synthetic drying-curve generator for pretraining.

Generates realistic multi-device indoor plant time series in the exact table schema
of `soil_humidity_api` (`device`, `preset`, `record`, `watering_event`, `weather`):

    h_{t+1} = h_t - (k_base * (h_t - h_min) * f(temp, light, RH)) + eps_t

Usage:
    python ml/scripts/generate_synthetic.py --n-devices 12 --days 60 --seed 42
    python ml/scripts/generate_synthetic.py --calibration-json ml/artifacts/eda_calibration.json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ml.config import SYNTHETIC_DATA_DIR


@dataclass
class PlantProfile:
    device_id: int
    location_id: int
    k_base: float
    h_min: float
    watering_threshold: float
    post_watering_peak: float
    indoor_temp_base: float
    light_exposure: float
    sensor_noise_std: float
    soak_in_hours: int


DEFAULT_CALIBRATION = {
    "k_base_range": [0.008, 0.028],
    "h_min_range": [12.0, 22.0],
    "threshold_range": [24.0, 42.0],
    "peak_humidity_range": [74.0, 92.0],
    "indoor_temp_range": [19.5, 25.0],
    "light_exposure_range": [0.4, 1.3],
    "sensor_noise_std": 0.45,
    "spike_prob": 0.002,
    "short_gap_prob": 0.008,
    "long_gap_prob": 0.001,
    "unlogged_watering_prob": 0.08,
}


def generate_weather(
    timestamps: pd.DatetimeIndex,
    n_locations: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Simulate realistic hourly outdoor weather per location."""
    n = len(timestamps)
    hours = timestamps.hour.to_numpy()
    days = np.arange(n) / 24.0
    rows = []

    for loc_id in range(1, n_locations + 1):
        base_temp = rng.uniform(10.0, 22.0)
        synoptic_temp = 4.0 * np.sin(2 * np.pi * days / rng.uniform(5.0, 9.0) + rng.uniform(0, 2 * np.pi))
        diurnal_temp = 5.5 * np.sin(2 * np.pi * (hours - 9) / 24.0)
        temp = base_temp + synoptic_temp + diurnal_temp + rng.normal(0, 0.8, n)

        # Smooth cloud cover in [0, 100] via AR(1)
        cloud = np.empty(n)
        cloud[0] = rng.uniform(10.0, 85.0)
        for i in range(1, n):
            cloud[i] = 0.92 * cloud[i - 1] + 0.08 * rng.uniform(0, 100) + rng.normal(0, 5.0)
        cloud = np.clip(cloud, 0.0, 100.0)

        # Relative humidity inversely related to temperature + cloudiness
        rel_hum = np.clip(
            62.0 - 1.4 * (temp - base_temp) + 0.18 * (cloud - 50.0) + rng.normal(0, 3.0, n),
            20.0,
            98.0,
        )
        wind = np.clip(rng.gamma(shape=2.0, scale=4.5, size=n), 0.0, 45.0)

        rows.append(
            pd.DataFrame(
                {
                    "location_id": loc_id,
                    "temperature": np.round(temp, 1),
                    "cloud_cover": np.clip(np.rint(cloud), 0, 100).astype(int),
                    "relative_humidity": np.clip(np.rint(rel_hum), 0, 100).astype(int),
                    "wind_speed": np.round(wind, 1),
                    "timestamp": timestamps,
                }
            )
        )

    return pd.concat(rows, ignore_index=True)


def drying_multiplier(
    indoor_temp: float,
    indoor_light: float,
    outdoor_rh: float,
    outdoor_temp: float,
) -> float:
    """Dimensionless evapotranspiration multiplier f(temp, light, RH).

    `indoor_light` is on the ESP32 0-100 percentage scale.
    """
    temp_factor = 1.0 + 0.045 * (indoor_temp - 21.0) + 0.01 * (outdoor_temp - 16.0)
    light_factor = 0.72 + 0.58 * np.clip(indoor_light / 100.0, 0.0, 1.0)
    rh_factor = 1.15 - 0.004 * (outdoor_rh - 50.0)
    return float(np.clip(temp_factor * light_factor * rh_factor, 0.25, 3.0))


def simulate_device(
    profile: PlantProfile,
    weather_loc: pd.DataFrame,
    cfg: dict,
    rng: np.random.Generator,
    inject_artifacts: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate hourly sensor readings and watering events for one virtual plant."""
    weather_loc = weather_loc.sort_values("timestamp").reset_index(drop=True)
    n = len(weather_loc)
    timestamps = weather_loc["timestamp"]
    hours = timestamps.dt.hour.to_numpy()

    out_temp = weather_loc["temperature"].to_numpy()
    out_rh = weather_loc["relative_humidity"].to_numpy()
    out_cloud = weather_loc["cloud_cover"].to_numpy()

    # Indoor temperature tracks a damped version of outdoor temp + mild diurnal cycle
    indoor_temp = (
        profile.indoor_temp_base
        + 0.08 * (out_temp - np.mean(out_temp))
        + 0.6 * np.sin(2 * np.pi * (hours - 10) / 24.0)
        + rng.normal(0, 0.18, n)
    )

    # Indoor light on 0-100 scale: 0 at night, attenuated strongly by cloud cover
    solar_curve = np.maximum(0.0, np.sin(np.pi * (hours - 7) / 11.0))
    cloud_atten = 1.0 - 0.75 * (out_cloud / 100.0)
    raw_light = 75.0 * profile.light_exposure * solar_curve * cloud_atten + rng.normal(0, 2.0, n)
    indoor_light = np.where(solar_curve > 0.0, np.clip(np.rint(raw_light), 0.0, 100.0), 0.0)

    humidity = np.empty(n, dtype=float)
    humidity[0] = rng.uniform(profile.watering_threshold + 10.0, profile.post_watering_peak)

    watering_rows: list[dict] = []
    soak_remaining = 0
    soak_step_gain = 0.0

    for t in range(n - 1):
        # Trigger watering when humidity reaches the user's personal threshold (with slight human jitter)
        trigger_level = profile.watering_threshold + rng.normal(0, 1.5)
        if soak_remaining == 0 and humidity[t] <= trigger_level:
            target_peak = np.clip(profile.post_watering_peak + rng.normal(0, 2.5), 65.0, 98.0)
            soak_remaining = profile.soak_in_hours
            soak_step_gain = max(12.0, target_peak - humidity[t]) / soak_remaining

            is_unlogged = inject_artifacts and (rng.random() < cfg["unlogged_watering_prob"])
            if not is_unlogged:
                watering_rows.append(
                    {
                        "device_id": profile.device_id,
                        "preset_id": int(rng.choice([1, 2, 3])),
                        "trigger_type": str(rng.choice(["MANUAL", "SCHEDULED", "AUTO"], p=[0.6, 0.25, 0.15])),
                        "timestamp": timestamps.iloc[t] + np.timedelta64(int(rng.integers(2, 40)), "m"),
                    }
                )

        if soak_remaining > 0:
            humidity[t + 1] = np.clip(humidity[t] + soak_step_gain + rng.normal(0, 0.6), 0.0, 100.0)
            soak_remaining -= 1
        else:
            mult = drying_multiplier(indoor_temp[t], indoor_light[t], out_rh[t], out_temp[t])
            decay = profile.k_base * max(0.0, humidity[t] - profile.h_min) * mult
            eps = rng.normal(0.0, profile.sensor_noise_std)
            humidity[t + 1] = np.clip(humidity[t] - decay + eps, 0.0, 100.0)

    # Quantize humidity to Integer [0, 100] like ESP32 `Record.humidity`
    quantized_hum = np.clip(np.rint(humidity), 0, 100).astype(int)

    # Optional realistic IoT artifacts: single-sample spikes and Wi-Fi/battery gaps
    keep_mask = np.ones(n, dtype=bool)
    if inject_artifacts:
        spike_idx = np.where(rng.random(n) < cfg["spike_prob"])[0]
        for idx in spike_idx:
            delta = int(rng.choice([-18, -14, 15, 20]))
            quantized_hum[idx] = int(np.clip(quantized_hum[idx] + delta, 0, 100))

        t = 1
        while t < n - 1:
            r = rng.random()
            if r < cfg["long_gap_prob"]:
                gap_len = int(rng.integers(4, 12))
                keep_mask[t : min(n, t + gap_len)] = False
                t += gap_len
            elif r < cfg["long_gap_prob"] + cfg["short_gap_prob"]:
                gap_len = int(rng.integers(1, 3))
                keep_mask[t : min(n, t + gap_len)] = False
                t += gap_len
            else:
                t += 1

    # Realistic ESP32 deep-sleep RTC drift (~ -45s/hour, periodically resynced) + random minute offset
    if inject_artifacts:
        start_offset_sec = int(rng.integers(0, 3600))
        drift_per_hour = float(rng.uniform(-55.0, -35.0))
        # Drift accumulates over 24h cycles before NTP/reconnect resync so timestamps stay phase-aligned
        cycle_step = np.arange(n) % 24
        cumulative_drift = np.rint(start_offset_sec + cycle_step * drift_per_hour + rng.normal(0, 4.0, n)).astype(int)
    else:
        cumulative_drift = np.zeros(n, dtype=int)
    jittered_ts = timestamps + pd.to_timedelta(cumulative_drift, unit="s")

    records_df = pd.DataFrame(
        {
            "device_id": profile.device_id,
            "humidity": quantized_hum,
            "temperature": np.round(indoor_temp, 1),
            "light_level": np.round(indoor_light, 1),
            "timestamp": jittered_ts,
        }
    ).loc[keep_mask].reset_index(drop=True)

    waterings_df = pd.DataFrame(
        watering_rows,
        columns=["device_id", "preset_id", "trigger_type", "timestamp"],
    )
    return records_df, waterings_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate physics-informed synthetic plant drying datasets.")
    parser.add_argument("--n-devices", type=int, default=12, help="Number of virtual plants/devices.")
    parser.add_argument("--n-locations", type=int, default=3, help="Number of outdoor weather locations.")
    parser.add_argument("--days", type=int, default=60, help="Number of simulated days per device.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--start-date", default="2026-09-01 00:00:00", help="Start timestamp (UTC/local naive).")
    parser.add_argument("--no-artifacts", action="store_true", help="Disable gaps, spikes, and unlogged waterings.")
    parser.add_argument("--calibration-json", type=Path, default=None, help="Optional JSON overriding default physics params.")
    parser.add_argument("--out-dir", type=Path, default=SYNTHETIC_DATA_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    cfg = dict(DEFAULT_CALIBRATION)
    if args.calibration_json is not None and args.calibration_json.exists():
        cfg.update(json.loads(args.calibration_json.read_text(encoding="utf-8")))

    timestamps = pd.date_range(start=args.start_date, periods=args.days * 24, freq="1h")
    weather_df = generate_weather(timestamps, n_locations=args.n_locations, rng=rng)

    profiles: list[PlantProfile] = []
    record_frames: list[pd.DataFrame] = []
    watering_frames: list[pd.DataFrame] = []
    device_rows: list[dict] = []

    for dev_id in range(1, args.n_devices + 1):
        loc_id = ((dev_id - 1) % args.n_locations) + 1
        profile = PlantProfile(
            device_id=dev_id,
            location_id=loc_id,
            k_base=float(rng.uniform(*cfg["k_base_range"])),
            h_min=float(rng.uniform(*cfg["h_min_range"])),
            watering_threshold=float(rng.uniform(*cfg["threshold_range"])),
            post_watering_peak=float(rng.uniform(*cfg["peak_humidity_range"])),
            indoor_temp_base=float(rng.uniform(*cfg["indoor_temp_range"])),
            light_exposure=float(rng.uniform(*cfg["light_exposure_range"])),
            sensor_noise_std=float(cfg["sensor_noise_std"]),
            soak_in_hours=int(rng.choice([1, 2])),
        )
        profiles.append(profile)

        w_loc = weather_df.loc[weather_df["location_id"] == loc_id]
        rec_df, wat_df = simulate_device(
            profile=profile,
            weather_loc=w_loc,
            cfg=cfg,
            rng=rng,
            inject_artifacts=not args.no_artifacts,
        )
        record_frames.append(rec_df)
        watering_frames.append(wat_df)
        device_rows.append(
            {
                "id": dev_id,
                "location_id": loc_id,
                "last_seen": rec_df["timestamp"].max(),
            }
        )

    device_df = pd.DataFrame(device_rows)
    preset_df = pd.DataFrame(
        [
            {"id": 1, "watering_time": 5, "pattern": "CONTINUOUS", "steps": None, "delay": None},
            {"id": 2, "watering_time": 10, "pattern": "STEP", "steps": 3, "delay": 5},
            {"id": 3, "watering_time": 15, "pattern": "STEP", "steps": 4, "delay": 5},
        ]
    )
    all_records = pd.concat(record_frames, ignore_index=True)
    all_waterings = pd.concat(watering_frames, ignore_index=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device_df.to_csv(args.out_dir / "device.csv", index=False)
    preset_df.to_csv(args.out_dir / "preset.csv", index=False)
    all_records.to_csv(args.out_dir / "record.csv", index=False)
    all_waterings.to_csv(args.out_dir / "watering_event.csv", index=False)
    weather_df.to_csv(args.out_dir / "weather.csv", index=False)

    meta = {
        "seed": args.seed,
        "days": args.days,
        "n_devices": args.n_devices,
        "n_locations": args.n_locations,
        "artifacts_injected": not args.no_artifacts,
        "calibration": cfg,
        "profiles": [asdict(p) for p in profiles],
    }
    (args.out_dir / "synthetic_ground_truth.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(
        f"[OK] Generated synthetic dataset in {args.out_dir}:\n"
        f"     devices={len(device_df)}, records={len(all_records):,}, "
        f"watering_events={len(all_waterings):,}, weather={len(weather_df):,}"
    )


if __name__ == "__main__":
    main()
