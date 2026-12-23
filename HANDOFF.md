# Agent Handoff — Soil Humidity Predictor (`ml/`)

Use this document to resume the project seamlessly on another machine without losing context.

---

## 1. Project Overview & Architecture

- **Parent Backend:** `soil_humidity_api` (Spring Boot + ESP32 + MySQL + Open-Meteo), located in a separate repository.
- **This Repository:** Offline Python ML pipeline (`ml/`) that trains, evaluates, and exports a global drying-rate regression model to **ONNX** (`drying_model.onnx`) for in-process inference inside Spring Boot (`onnxruntime`), paired with lightweight per-device statistical personalization in Java.
- **Problem Formulation:**
  1. **Global ML Model (ONNX):** Predict hourly soil humidity change $\Delta h_t = h_{t+1} - h_t \le 0$ between waterings using 9 forecast-compatible features.
  2. **Per-Device Personalization (Shrinkage):**
     - `threshold` $= \dfrac{n \cdot \text{median}(h_{\text{pre-watering}}) + k_t \cdot 30.0}{n + k_t}$ ($k_t = 3$)
     - `drySpeedFactor` $= \text{clip}\!\left(\dfrac{n \cdot r_{\text{obs}} + k_s \cdot 1.0}{n + k_s},\ 0.3,\ 3.0\right)$ ($k_s = 3$, $r_{\text{obs}} = \dfrac{\text{median}(\Delta h_{\text{actual}})}{\text{median}(\Delta h_{\text{global}})}$)
  3. **72h Forecast Rollout:** Starting from current humidity $h_0$, iterate $\hat{h}_{t+k} = \hat{h}_{t+k-1} + \text{drySpeedFactor} \cdot \hat{\Delta h}_{\text{global}}(x_{t+k-1})$ for $k = 1 \dots 72$ to compute `hoursUntilWatering` and `predictedWateringAt`.
- **Data Strategy (Academic Integrity):**
  - User currently has **1 physical ESP32 device** collecting ~2 weeks of real data (~336 hourly rows, ~2–4 cycles).
  - **Train / CV set:** Physics-informed synthetic dataset (calibrated to real EDA statistics once 2 weeks of real data are collected).
  - **Personalization + Test set:** **100% real, untouched cycles** (split chronologically per device; never extrapolate/duplicate real rows into the test set).

---

## 2. Current State — Milestone 1 Complete

All Milestone 1 files are built and verified end-to-end on Python 3.12:

| File | Purpose | Status |
| :--- | :--- | :--- |
| `ml/requirements.txt` | Full dependency list (`scikit-learn`, `lightgbm`, `shap`, `skl2onnx`, `onnxmltools`, `onnxruntime`, `jupyterlab`, `PyMySQL`, `SQLAlchemy`, etc.) | Done & tested |
| `ml/config.py` | Shared paths, exact `FEATURE_COLUMNS` order, preprocessing constants, shrinkage defaults | Done |
| `ml/scripts/export_data.py` | Read-only MySQL $\rightarrow$ CSV/Parquet exporter for `device`, `preset`, `record`, `watering_event`, `weather` | Done & tested against real DB |
| `ml/scripts/generate_synthetic.py` | Physics-informed multi-plant dry-down generator aligned to real DB schema & sensor scales, with `--calibration-json` hook | Done, calibrated to real schema |
| `ml/src/preprocessing.py` | Rolling median spike filter (window=3), 1h resampling, $\le 2\text{h}$ interpolation / $> 2\text{h}$ gap splitting, weather `merge_asof` + 3h `ffill`, logged + unlogged ($\ge +10\%$) watering segmentation, soak-in peak discard (0–2h), 9 leakage-free features | Done & smoke-tested |

### Verified Smoke-Test Output
- `generate_synthetic.py` (12 devices, 60 days, seed 42): `16,861` records, `209` watering events, `4,320` weather rows, 0 warnings.
- `prepare_dataset(SYNTHETIC_DATA_DIR)`: **16,667 modeling rows across 267 cycles**, `light_level` in `0.0–80.0`, 0 NaNs, all `delta_humidity <= 0`.

---

## 3. Real Database Schema & Sensor Quirks Discovered

An initial 8-row export from the real MySQL database (`soil_humidity_db`) revealed these exact details — **do not regress them**:

1. **`preset` table:** `pattern` values are `CONTINUOUS` and `STEP` (not `PULSE`). For `CONTINUOUS`, `steps` and `delay` are `NULL`. `watering_time` example: `5`.
2. **`record.light_level`:** Measured on a **`0–100` scale** (e.g., `15.0, 18.0, 10.0, 0.0` on an overcast day), **not** `0–1500` lux.
3. **`record.humidity`:** Integer `0–100` (quantized).
4. **`record.temperature`:** 1 decimal place, stable indoor range (~`22.4–23.7 °C`).
5. **`record.timestamp`:** Exhibits ESP32 deep-sleep RTC drift of ~`-45s/hour` (e.g., `09:26:48` $\rightarrow$ `10:26:19` $\rightarrow$ `11:25:25`).
6. **`weather` table:** `cloud_cover` and `relative_humidity` are **integers** (`0–100`); `temperature` and `wind_speed` have 1 decimal place. Occasional hourly rows are missing (handled by `merge_asof` + `ffill(limit=3)`).
7. **`wind_speed`:** Kept in `weather.csv` for EDA only; **excluded** from model features because outdoor wind has negligible direct effect on indoor potted plants.

---

## 4. Exact Feature & Target Contract (`ml/config.py`)

```python
FEATURE_COLUMNS = [
    "humidity_current",      # h_{t+k-1} (recursive at forecast time)
    "hours_since_watering",  # +1 per forecast step
    "indoor_temp_est",       # causal 24h trailing mean of Record.temperature
    "indoor_light_est",      # causal 7d same-hour mean of Record.light_level, cloud-scaled
    "outdoor_temp",          # Open-Meteo temperature_2m
    "outdoor_rel_humidity",  # Open-Meteo relative_humidity_2m
    "outdoor_cloud_cover",   # Open-Meteo cloud_cover
    "hour_sin",              # sin(2*pi*hour/24)
    "hour_cos",              # cos(2*pi*hour/24)
]
TARGET_COLUMN = "delta_humidity"  # min(h_{t+1} - h_t, 0.0)
GROUP_COLUMN  = "cycle_id"        # used for GroupKFold(n_splits=5)
```

---

## 5. Setup on Laptop

```powershell
# 1. Create virtual environment (Python 3.12 recommended for wheel compatibility)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r ml/requirements.txt

# 2. Generate synthetic pretraining dataset (gitignored)
python ml/scripts/generate_synthetic.py

# 3. (Optional) Pull latest real MySQL snapshot (prompts securely for password)
python ml/scripts/export_data.py --host mihai-server.tail5051c8.ts.net --port 3306 --database soil_humidity_db --user mihai
```

---

## 6. Next Steps (Remaining Roadmap)

Resume starting at **Milestone 2**:

- [ ] **Milestone 2 — EDA Notebook (`ml/notebooks/01_eda_and_quality.ipynb`)**
  - Configurable `DATA_SOURCE` toggle (`"raw"` vs `"synthetic"`).
  - Table counts, descriptive stats (mean, std, quantiles, skewness), target $\Delta h_t$ distribution.
  - IoT quality audit: inter-arrival $\Delta t_i$ histogram (deep-sleep drift & gaps $> 2\text{h}$), duplicates, quantization ($\Delta h = 0$ rate), sensor spike detection, post-watering `[t-1h, t+3h]` percolation lag, unlogged jumps $\ge +10\%$, weather join coverage.
  - Visuals: time-series with watering markers, Pearson/Spearman correlation matrix (including `wind_speed` to document dropping it), per-device dry-down curves, pre-watering humidity boxplots.
  - Optional export of `ml/artifacts/eda_calibration.json` to calibrate `generate_synthetic.py` once 2 weeks of real data exist.

- [ ] **Milestone 3 — Prep & Model Comparison Notebooks**
  - `ml/notebooks/02_prep_and_features.ipynb`: Verify `prepare_dataset()`, inspect cycle durations, check leakage-free `scikit-learn` `Pipeline` / `ColumnTransformer`, save processed Parquet to `ml/data/processed/`.
  - `ml/notebooks/03_model_comparison.ipynb`: `GroupKFold(n_splits=5)` grouped by `cycle_id` across 5 models + ensembles:
    1. Ridge Regression (tune `alpha`)
    2. SVR (RBF) or MLPRegressor (tune `C`/`epsilon`/`gamma` or hidden sizes)
    3. Decision Tree Regressor
    4. Random Forest Regressor (Bagging — tune `n_estimators`, `max_depth`, `min_samples_leaf`)
    5. LightGBM or HistGradientBoostingRegressor (Boosting — tune `learning_rate`, `max_depth`, `num_leaves`, `n_estimators`)
    6. Optional VotingRegressor (Ridge + RF + LightGBM)
  - Summary comparison table: CV MAE/RMSE/$R^2$ (mean $\pm$ std), train time, single + 72-step rollout inference latency (ms), ONNX file size (KB).

- [ ] **Milestone 4 — Interpretability, Personalization & Ablation (`ml/notebooks/04_error_shap_and_eval.ipynb`)**
  - Residual analysis by humidity band (`70–100%`, `40–70%`, `<40%`), hour of day, and device.
  - Permutation Importance + TreeSHAP summary plots (verify physical sanity).
  - Implement shrinkage personalization (`threshold`, `drySpeedFactor`) and 72h recursive rollout evaluator.
  - 4-baseline ablation on held-out real test cycles (`+12h/+24h/+48h` MAE/RMSE + time-to-watering error in hours):
    1. Fixed threshold rule (`<30%`)
    2. Simple linear trend extrapolation (last 24h slope)
    3. Global ML model only (`drySpeedFactor = 1.0`, default threshold)
    4. Global ML model + per-device personalization

- [ ] **Milestone 5 — ONNX Export & Parity Check (`ml/scripts/export_onnx.py` or end of notebook 03/04)**
  - Export winning pipeline to `ml/artifacts/drying_model.onnx` + `ml/artifacts/model_metadata.json` (`skl2onnx` / `onnxmltools`).
  - Assert `max(|python_pred - onnxruntime_pred|) < 1e-5` on 100 test samples.

- [ ] **Milestone 6 — Spring Boot Integration (`soil_humidity_api` repo)**
  - Add composite DB indexes on `record(device_id, timestamp)`, `weather(location_id, timestamp)`, `watering_event(device_id, timestamp)`.
  - Add `com.microsoft.onnxruntime:onnxruntime` to `pom.xml`, copy `drying_model.onnx` & `model_metadata.json` to `src/main/resources/models/`.
  - Implement `DeviceMlProfile`, `NotificationLog`, `OnnxModelService`, `WeatherForecastService` (72h Open-Meteo cached 1h/location), `DevicePersonalizationService`, `PredictionService` (with fallback), `PredictionScheduler` (`0 15 * * * *`), and `GET /api/devices/{id}/prediction`.
