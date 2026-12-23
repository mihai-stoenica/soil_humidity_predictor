# Soil Humidity Predictor (`ml/`)

Offline Python ML pipeline for predicting when an indoor plant will next need watering (`soil_humidity_api` + ESP32 + Open-Meteo).

## Layout

```text
ml/
├── requirements.txt
├── config.py                       # Shared paths, feature order, and physics/personalization defaults
├── src/
│   └── preprocessing.py            # 1h resampling, gap splitting, spike filter, weather join, cycle segmentation, features
├── scripts/
│   ├── export_data.py              # Read-only MySQL -> CSV/Parquet export
│   └── generate_synthetic.py       # Physics-informed synthetic multi-plant dry-down generator
├── notebooks/                      # 01_eda -> 04_error_shap_and_eval
├── data/
│   ├── raw/                        # Real MySQL exports
│   ├── synthetic/                  # Simulated pretraining tables
│   └── processed/                  # Cleaned & feature-engineered datasets
└── artifacts/                      # drying_model.onnx & model_metadata.json
```

## Quick Start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r ml/requirements.txt

# 1. Generate synthetic pretraining data (no real data needed yet)
python ml/scripts/generate_synthetic.py

# 2. (When real MySQL data is ready) Export read-only snapshots
python ml/scripts/export_data.py --host localhost --port 3306 --database soil_humidity --user root
```
"# soil_humidity_predictor" 
