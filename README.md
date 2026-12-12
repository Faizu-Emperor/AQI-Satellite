# AQI Estimation from Satellite Imagery

Estimate ground-level PM2.5 (and CPCB AQI categories) for Delhi-NCR from Sentinel-2 patches, satellite aerosol/gas columns, and weather. See [PLAN.md](PLAN.md) for the full specification and staged pipeline.

## Setup (local)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .  # optional: adds src on PYTHONPATH via pyproject.toml
pytest
```

## Setup (Google Colab)

Open [notebooks/00_colab_setup.ipynb](notebooks/00_colab_setup.ipynb), then run training notebooks that invoke `scripts/*.py` with `--config configs/config.yaml`.

## Project layout

Code under `src/aqi/`, pipeline scripts under `scripts/`, configuration in `configs/config.yaml`. Large artifacts stay on Google Drive (`paths.drive_root` in config); not in git.

## Stage 1: fetch labels (OpenAQ)

Requires `OPENAQ_API_KEY` in the environment (or Colab **Secrets**).

```bash
export OPENAQ_API_KEY=your_key_here   # omit on Colab if using Secrets
python scripts/01_fetch_labels.py --config configs/config.yaml
# Re-run without re-downloading cached API responses:
python scripts/01_fetch_labels.py --config configs/config.yaml --resume
# Quick API check (5 locations, last 30 days):
python scripts/01_fetch_labels.py --config configs/config.yaml --smoke-test
```

Writes `data/stations.csv`, `data/labels/labels_daily.csv`, and QC plots under `outputs/figures/`.

## Stage 2: satellite export (Earth Engine)

Requires Stage 1 labels, Google Earth Engine auth, and `GEE_PROJECT` (GCP project with EE enabled). Mount Drive so `paths.drive_root` exists (default `/content/drive/MyDrive/aqi_project`).

```bash
# In Colab, after ee.Authenticate() — see command block below
python scripts/02_export_satellite_ee.py --config configs/config.yaml
python scripts/02_export_satellite_ee.py --config configs/config.yaml --resume
python scripts/02_export_satellite_ee.py --config configs/config.yaml --smoke-test
python scripts/02_export_satellite_ee.py --config configs/config.yaml --render-sample-grid
# Optional: batched Export.image.toDrive GeoTIFF tasks (RGB) per patch
python scripts/02_export_satellite_ee.py --config configs/config.yaml --submit-geotiff-tasks
```

Writes `.npy` patches under `{drive_root}/patches/`, scalars + `cloud_fraction` / `valid_fraction` in `{drive_root}/export_manifest.csv` (copy in `data/features/export_manifest.csv`).

## Stage 3: weather + calendar

Requires Stage 1 labels, Earth Engine (`GEE_PROJECT`), and optionally `CDSAPI_KEY` for CDS BLH (falls back to [Open-Meteo ERA5 archive](https://open-meteo.com/) when CDS is unavailable).

```bash
# ee.Authenticate() + ee.Initialize in Colab first (same as Stage 2)
python scripts/03_fetch_weather.py --config configs/config.yaml
python scripts/03_fetch_weather.py --config configs/config.yaml --resume
python scripts/03_fetch_weather.py --config configs/config.yaml --smoke-test
```

Writes `data/features/weather.csv`, caches under `data/features/cache/weather/`, and `outputs/figures/weather_feature_distributions.png`.

## Stage 4: merge dataset

Requires Stages 1–3 outputs (`labels_daily.csv`, `export_manifest.csv`, patch `.npy` on Drive, `weather.csv`). Does **not** fit scalers (train-split only in later stages).

```bash
python scripts/04_build_dataset.py --config configs/config.yaml
python scripts/04_build_dataset.py --config configs/config.yaml --smoke-test   # first 20 label rows
```

Writes `data/features/dataset.parquet` (includes `patch_path`, scalar/weather columns, `*_missing` indicators) and `outputs/data_audit.md`.

## Stage 5: splits

Requires `data/features/dataset.parquet` from Stage 4.

```bash
python scripts/05_make_splits.py --config configs/config.yaml
```

Writes `data/splits/strict_fold_{0-4}.json`, `temporal_holdout.json`, `random_reference.json` (reference-only flag), and `splits_metadata.json`. Validation indices are carved from train stations/dates only.

## Stage 6: tabular baselines

Requires `dataset.parquet` and split JSON files from Stages 4–5. Fits **median imputer** (and **StandardScaler** for Ridge) on **train indices only**.

```bash
python scripts/06_baselines.py --config configs/config.yaml
python scripts/06_baselines.py --config configs/config.yaml --smoke-test   # one protocol, subsampled rows
```

Writes `outputs/metrics/baselines.csv` (RMSE, MAE, R², CPCB category accuracy, within-1-category accuracy per protocol/fold/model).

## Stage 7: image-only CNN

Requires `dataset.parquet`, split JSON, and patch `.npy` files on Drive (`patch_path`). Mount Drive for checkpoints under `{drive_root}/checkpoints/image_only/`.

```bash
pip install -q timm torch torchvision
# Smoke test first (64 train samples, 1 epoch, fold 0):
python scripts/07_train_image_only.py --config configs/config.yaml --smoke-test
# Full leave-station-out training (5 folds, early stopping, AMP):
python scripts/07_train_image_only.py --config configs/config.yaml
python scripts/07_train_image_only.py --config configs/config.yaml --resume
# Single fold:
python scripts/07_train_image_only.py --config configs/config.yaml --fold 0
```

Logs: `outputs/runs/<run_id>/` (`train_log.csv`, `training_curves.png`, `metrics_fold_*.json`).

## Stage 8: multimodal fusion

CNN + tabular MLP fusion (optional NO2 / AQI heads and modality dropout in `configs/config.yaml` → `fusion:`). Two-phase training: frozen backbone, then finetune with discriminative LRs. Runs **5 strict folds + temporal holdout**, **3 seeds** `[42, 7, 123]`.

```bash
pip install -q timm torch torchvision
# Smoke first (64 samples, 1 epoch, temporal protocol):
python scripts/08_train_fusion.py --config configs/config.yaml --smoke-test
# Full run (long; GPU + Drive):
python scripts/08_train_fusion.py --config configs/config.yaml
python scripts/08_train_fusion.py --config configs/config.yaml --resume
```

Best checkpoints: `{drive_root}/checkpoints/fusion/<protocol>/fold_*/seed_*/<backbone>/best.pt`. Metrics: `outputs/metrics/fusion.csv`.

## Stage 9: ablations (A0–A6)

Strict leave-station-out folds, 3 seeds; input sets defined under `ablations.runs` in config. Resumable via `outputs/metrics/ablations_manifest.csv`.

```bash
python scripts/09_ablations.py --config configs/config.yaml --smoke-test
python scripts/09_ablations.py --config configs/config.yaml
python scripts/09_ablations.py --config configs/config.yaml --resume
```

Writes `outputs/metrics/ablations.csv` and `outputs/figures/ablations_rmse_bar.png`.

## Stage 10: Optuna tuning

SQLite studies on Drive (`{drive_root}/optuna/*.db`), resumable with `--resume`. Writes merged winners to `configs/best.yaml`.

```bash
pip install -q optuna xgboost lightgbm timm torch
# Smoke (3 trials each, short fusion epochs):
python scripts/10_tune.py --config configs/config.yaml --smoke-test
# Full tabular + fusion search:
python scripts/10_tune.py --config configs/config.yaml
python scripts/10_tune.py --config configs/config.yaml --resume
python scripts/10_tune.py --config configs/config.yaml --tabular-only
python scripts/10_tune.py --config configs/config.yaml --fusion-only
```

## Stage 11: ensemble blend

Uses **`configs/best.yaml`** when present (fall back: `configs/config.yaml`). Loads **3-seed** fusion checkpoints from Drive, averages PM₂.₅ predictions, fits **XGBoost + LightGBM** with tuned hyperparameters, learns **convex blend weights on strict OOF validation only** (each sample’s val fold), then scores **leave-station-out test** (per fold + pooled `fold=-1`).

Requires fusion `best.pt` per strict fold/seed (re-run Stage 8 with `best.yaml`, or pass `--train-missing-fusion`).

```bash
pip install -q xgboost lightgbm timm torch
python scripts/11_ensemble_blend.py --config configs/best.yaml --smoke-test
python scripts/11_ensemble_blend.py --config configs/best.yaml
python scripts/11_ensemble_blend.py --config configs/best.yaml --train-missing-fusion
```

Writes `outputs/metrics/ensemble.csv`, `outputs/metrics/ensemble_weights.json`, and prints whether the **blend beats the best single model** on pooled strict test.

## Stage 12: evaluation & explainability

Builds the strict-split **blend** prediction table (reads Stage 11 weights when present), writes metrics/breakdowns/plots under `outputs/report/`, and generates **`outputs/report/results.md`**.

```bash
pip install -q xgboost lightgbm timm torch shap grad-cam matplotlib
python scripts/12_evaluate_explain.py --config configs/best.yaml --smoke-test
python scripts/12_evaluate_explain.py --config configs/best.yaml
python scripts/12_evaluate_explain.py --config configs/best.yaml --skip-gradcam --skip-shap
```

Artifacts include confusion matrix, per-station/season/cloud/AQI-category CSVs, pred-vs-actual & residual plots, time series for 3 stations, XGBoost importance, SHAP summary, and Grad-CAM overlays (optional ± band from fusion seed spread).

## Stage 13: model export & inference

Packages the **fold-0 / 3-seed** fusion checkpoints, tuned **XGBoost + LightGBM**, tabular scaler, blend weights, and report metrics into `models/`. The app uses **`src/aqi/inference.predict`**.

```bash
pip install -q xgboost lightgbm timm torch
python scripts/13_export_model.py --config configs/best.yaml --smoke-test
python scripts/13_export_model.py --config configs/best.yaml
python scripts/13_export_model.py --config configs/best.yaml --export-onnx

# Hugging Face Hub (after export; needs `huggingface-cli login`)
python scripts/push_hf_hub.py --repo-id YOUR_USER/aqi-delhi-fusion --config configs/config.yaml
```

Writes `models/fusion_final.pt`, `models/xgb_final.json`, `models/lgb_final.txt`, `models/scaler.pkl`, `models/metadata.json`, `models/regression_check.json`, and optional `models/fusion_final.onnx`.

```python
from aqi.inference import predict
result = predict(patch_array, {"t2m": 301.0, "aod_047": 0.42})
# {"pm25": 78.2, "aqi_category": "Moderate", "uncertainty": 1.05}
```

## Web app (Streamlit)

Five tabs: **Live Map**, **Predict**, **Explain**, **Trends**, **Model Card**. All live predictions go through `src/aqi/inference.predict`. Default data: `app/assets/manifest.json` (+ patches). Live Earth Engine is **off** unless `app.live_earth_engine: true` in config (not implemented in the prototype UI).

```bash
pip install -r app/requirements.txt
# Optional: refresh assets from Stage 12 parquet
python scripts/build_app_assets.py
python scripts/13_export_model.py --config configs/best.yaml   # models/ for live inference button

streamlit run app/streamlit_app.py
```

### Docker

```bash
docker build -t aqi-satellite-app .
docker run -p 8501:8501 aqi-satellite-app
# Open http://localhost:8501
```

### Hugging Face Spaces

1. Create a **Streamlit** Space (SDK → Streamlit).
2. Push this repo (or mirror `app/`, `src/aqi/`, `configs/`, `models/`, `app/assets/`).
3. Set **Space secrets**: none required for demo assets; add `HF_TOKEN` only if pulling a private model repo.
4. Add a `README.md` in the Space with `sdk: streamlit` and `app_file: app/streamlit_app.py`, or use the repo root with:

```yaml
---
title: AQI Satellite Delhi
sdk: streamlit
app_file: app/streamlit_app.py
---
```

5. `requirements.txt`: use `app/requirements.txt` (symlink or copy to repo root for Spaces default).
6. Upload exported weights (`models/fusion_final.pt`, `xgb_final.json`, `lgb_final.txt`, `scaler.pkl`, `metadata.json`) via `git lfs` or `python scripts/push_hf_hub.py` and download in a Space startup script if files are too large for git.
7. Verify **Predict → Run model inference** and the Model Card tab in a private browser window.

## Status

Stages 1–13 and the Streamlit prototype (PLAN §7) are implemented.