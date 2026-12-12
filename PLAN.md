# AQI Estimation from Satellite Imagery: Project Spec (for Cursor)

> Put this file at the repo root as `PLAN.md`. Copy Section 13 into `.cursor/rules/project.mdc` so the agent always follows it.
> Work **one stage at a time**. After each stage: run the acceptance check, print results, then stop and wait for confirmation.

---

## 0. Agent Rules (non-negotiable)

1. Code is written in Cursor (local repo). Training runs on **Google Colab (T4 GPU)**. Colab notebooks are thin wrappers that `git clone`/`git pull` the repo and call scripts in `src/` and `scripts/`.
2. All paths, hyperparameters, station lists, and date ranges live in `configs/config.yaml`. No hardcoded paths.
3. Large data (rasters, patches, checkpoints) lives on Google Drive at `/content/drive/MyDrive/aqi_project/`. Only code, configs, small CSVs, and the final model go to git.
4. **No data leakage.** Never use a random row split. Use station-grouped and time-based splits only (Section 6).
5. Fix seeds (`42`, plus `[42, 7, 123]` for ensembles). Log every run (config, metrics, git hash) to `outputs/runs/<run_id>/`.
6. Every script must be re-runnable and idempotent (skip already-downloaded files, resume from checkpoints, since Colab disconnects).
7. Use only **public datasets**. Never fabricate or interpolate labels. Missing satellite data stays NaN with a mask flag.
8. Report all metrics honestly, including the weak ones (strict split vs. easy split).

---

## 1. Goal and Scope

| Item | Decision |
|---|---|
| Task | Estimate ground-level **PM2.5 (µg/m³)** from satellite data, then convert to **CPCB AQI category**. Secondary target: NO2. |
| Region | Delhi-NCR |
| Temporal resolution | Daily |
| Input modalities | Satellite image patches + satellite AOD/gas columns + weather + calendar features |
| Final deliverables | (1) trained model file, (2) metrics + ablation report, (3) web app prototype, (4) README + Colab notebooks |

**CPCB PM2.5 24h breakpoints (µg/m³):** Good 0-30, Satisfactory 31-60, Moderate 61-90, Poor 91-120, Very Poor 121-250, Severe 250+.

---

## 2. Environment

- Python 3.10+, PyTorch, torchvision, timm, scikit-learn, xgboost, lightgbm, optuna, pandas, geopandas, rasterio, earthengine-api, geemap, shap, grad-cam (`pytorch-grad-cam`), streamlit, fastapi, uvicorn, folium, plotly, huggingface_hub.
- `requirements.txt` (local + app) and `requirements-colab.txt` (training).
- Earth Engine: `ee.Authenticate()` then `ee.Initialize(project=<GEE_PROJECT>)` read from config/env var. Tell the user when manual auth is needed.
- API keys (OpenAQ, CDS) are read from env vars / Colab secrets. Never commit them.

---

## 3. Repo Structure

```
aqi-satellite/
├── PLAN.md
├── README.md
├── requirements.txt
├── requirements-colab.txt
├── .cursor/rules/project.mdc
├── configs/
│   └── config.yaml
├── data/                      # small files only (gitignored for big ones)
│   ├── stations.csv
│   ├── labels/                # station-day PM2.5 / NO2
│   ├── features/              # merged tabular features
│   └── splits/                # saved split indices (json/csv)
├── scripts/
│   ├── 01_fetch_labels.py
│   ├── 02_export_satellite_ee.py
│   ├── 03_fetch_weather.py
│   ├── 04_build_dataset.py
│   ├── 05_make_splits.py
│   ├── 06_baselines.py
│   ├── 07_train_image_only.py
│   ├── 08_train_fusion.py
│   ├── 09_ablations.py
│   ├── 10_tune.py
│   ├── 11_ensemble_blend.py
│   ├── 12_evaluate_explain.py
│   └── 13_export_model.py
├── src/aqi/
│   ├── config.py
│   ├── aqi_utils.py           # CPCB breakpoints, category conversion
│   ├── data/                  # dataset.py, transforms.py, patches.py
│   ├── models/                # fusion.py, image_branch.py, tabular_branch.py
│   ├── train/                 # loop.py, losses.py, callbacks.py
│   ├── eval/                  # metrics.py, gradcam.py, shap_utils.py
│   └── inference.py           # load model + predict (shared with app)
├── notebooks/
│   ├── 00_colab_setup.ipynb   # mount Drive, clone repo, install, auth
│   ├── 01_data_pipeline.ipynb
│   ├── 02_train.ipynb
│   └── 03_eval_export.ipynb
├── app/
│   ├── streamlit_app.py
│   ├── api.py                 # optional FastAPI
│   ├── assets/                # sample patches, precomputed predictions
│   └── requirements.txt
├── models/                    # final exported model + scaler + metadata.json
├── outputs/                   # runs, figures, metrics tables
└── tests/                     # unit tests for aqi_utils, dataset, splits
```

---

## 4. Public Data Sources

| Type | Source | Use |
|---|---|---|
| Ground truth (primary) | **OpenAQ** (v3 API, free key) for Delhi-NCR PM2.5 / NO2 stations | Daily station labels |
| Ground truth (backup/long history) | **CPCB** via data.gov.in / CPCB portal; Kaggle "Air Quality Data in India (2015-2020)" | Extra history, validation of labels |
| Optical imagery | **Sentinel-2 L2A** (`COPERNICUS/S2_SR_HARMONIZED`), optionally Landsat 8/9 | Image patches around stations |
| Aerosol | **MODIS MAIAC AOD** (`MODIS/061/MCD19A2_GRANULES`) | AOD feature + optional extra channel |
| Gases/aerosol index | **Sentinel-5P TROPOMI** (`COPERNICUS/S5P/OFFL/L3_NO2`, `_CO`, `_AER_AI`) | NO2/CO columns, UV aerosol index |
| Weather | **ERA5 / ERA5-Land** (via GEE `ECMWF/ERA5_LAND/DAILY_AGGR`); boundary layer height from ERA5 single levels via CDS API (or Open-Meteo archive as fallback) | Temp, humidity/dewpoint, wind u/v, pressure, precipitation, BLH |
| Static context (optional) | SRTM elevation, ESA WorldCover, WorldPop, VIIRS night lights | Extra tabular features |

Document the exact collection IDs, date ranges, and version in `docs/data_sources.md` with download dates.

---

## 5. Pipeline Stages

Each stage lists **deliverable** and **acceptance check**. Mark a stage done only when the check passes.

### Stage 1: Ground-truth labels (`01_fetch_labels.py`)
- Pull hourly/daily PM2.5 (and NO2) for all Delhi-NCR stations within the config date range.
- Clean: remove negatives, physically impossible values (> 1000 µg/m³), sensor flatlines; require >= 18 valid hours/day to form a daily mean.
- Output `data/stations.csv` (id, name, lat, lon) and `data/labels/labels_daily.csv` (station_id, date, pm25, no2, n_hours).
- **Check:** station count, valid station-days per station, date coverage plot, and label histogram saved to `outputs/figures/`.

### Stage 2: Satellite export (`02_export_satellite_ee.py`)
- For each station-day with a label, export:
  - **Image patch:** Sentinel-2 median composite (cloud-masked with SCL/QA60) over a +/-3-day window, 128x128 or 224x224 px centered on the station (bands: B4, B3, B2 plus optionally B8, B11). Save as `.npy`/GeoTIFF on Drive.
  - **Scalar features:** MAIAC AOD (047 and 055), S5P NO2/CO/AER_AI mean within a 5 km buffer, valid-pixel fraction.
- Use batched `Export` tasks or `sampleRectangle` for small patches. Handle EE quotas with retries, sleeps, and a resume manifest (`export_manifest.csv`).
- Record `cloud_fraction` and `valid_fraction` per patch.
- **Check:** manifest shows >= 95% requested rows exported; sample 12 random patches rendered to a grid image.

### Stage 3: Weather and static features (`03_fetch_weather.py`)
- Daily mean per station: t2m, dewpoint/RH, wind speed, wind direction (sin/cos), surface pressure, precipitation, BLH.
- Add calendar features: day-of-year (sin/cos), weekday, month, and optionally a stubble-burning-season flag (Oct-Nov).
- **Check:** no unexpected NaN blocks; distribution plots per feature.

### Stage 4: Merge and preprocessing (`04_build_dataset.py`)
- Join labels + scalar satellite + weather on (station_id, date). Output `data/features/dataset.parquet` and an index linking each row to its patch file.
- Missing handling: keep NaN + `*_missing` indicator columns for tree models; for the neural net, impute with train-set median + indicator.
- Drop rows where patch `valid_fraction` < 0.5 (configurable). Log how many were dropped and why.
- Fit scalers on **train split only**, save to `models/scaler.pkl`.
- Patch normalization: per-band mean/std computed on train set.
- **Check:** final row count, per-station counts, missingness table, a data audit report `outputs/data_audit.md`.

### Stage 5: Splits (`05_make_splits.py`), critical
Create and save **three** protocols (store indices to `data/splits/`):
1. **Strict (primary): leave-station-out.** `GroupKFold` by station_id (5 folds). The held-out station is never seen in training.
2. **Temporal holdout:** train on earlier dates, test on the last ~20% by date, stations shared.
3. **Easy/reference (reporting only):** random split, to show the gap. Clearly labeled as optimistic.
- Validation set for early stopping is carved from the **training** stations/dates only.
- **Check:** unit test asserting zero station overlap (strict) and zero date overlap (temporal).

### Stage 6: Baselines (`06_baselines.py`)
- Models: Ridge, Random Forest, XGBoost, LightGBM on tabular features only (AOD, S5P, weather, calendar).
- Optional image-feature baseline: pretrained ResNet embeddings + Ridge/XGBoost.
- Report on all three split protocols.
- **Check:** `outputs/metrics/baselines.csv` with RMSE, MAE, R², category accuracy, within-1-category accuracy, per protocol.

### Stage 7: Image-only CNN (`07_train_image_only.py`)
- Backbone: **EfficientNet-B0** or **ResNet18** (timm, ImageNet-pretrained). For >3 bands, adapt the first conv by averaging/replicating pretrained weights.
- Head: global pool -> dropout -> linear (1 output, PM2.5; log1p-transform target optional).
- Loss: Huber (SmoothL1). Optimizer: AdamW. Scheduler: cosine with warmup. AMP on. Batch size 32-64.
- Augmentations (satellite-safe): random flips, 90-degree rotations, small random crop/shift, mild Gaussian noise. No strong color jitter.
- **Check:** training curves saved; metrics on strict split fold 1 at minimum, then all folds.

### Stage 8: Multimodal fusion model (`08_train_fusion.py`), main model
```
Patch (C x H x W) -> CNN backbone (EffNet-B0/ResNet18) -> 256-d image embedding ─┐
Tabular (AOD, S5P, weather, calendar, masks) -> MLP (128 -> 128) ────────────────┼─> concat -> MLP (256 -> 64) -> PM2.5
                                                                                  ┘                       (+ optional NO2 head)
```
- Optional: **multi-task** (PM2.5 + NO2 heads, shared trunk) and an auxiliary AQI-category classification head.
- Optional: modality dropout (randomly zero the image or tabular branch during training) for robustness.
- Two-phase training: (a) freeze backbone, train heads ~5 epochs, LR 1e-3; (b) unfreeze, discriminative LR (backbone 1e-4, heads 1e-3), cosine decay, early stopping on val RMSE (patience 8).
- Run on all strict folds + temporal holdout. 3 seeds each.
- **Check:** `outputs/metrics/fusion.csv`; best checkpoint per fold in Drive; training time per run logged.

### Stage 9: Ablations (`09_ablations.py`)
Train/evaluate the same architecture with these input sets (strict split, 3 seeds):

| ID | Inputs |
|---|---|
| A0 | Calendar only (sanity floor) |
| A1 | Weather only |
| A2 | Image only |
| A3 | Satellite scalars only (AOD + S5P) |
| A4 | Image + AOD/S5P |
| A5 | Image + AOD/S5P + weather (full model) |
| A6 | Tabular-only XGBoost with all features (strongest non-image baseline) |

Output a single ablation table + bar chart. **This is the core resume story**: show what the image actually adds beyond AOD and weather. Report it honestly even if the gain is small.

### Stage 10: Fine-tuning and hyperparameter search (`10_tune.py`)
- **Optuna** for XGBoost/LightGBM (depth, learning rate, subsample, colsample, regularization; 50-100 trials, GroupKFold objective).
- **Optuna** for the fusion model (backbone choice, LR, weight decay, dropout, embedding size, patch size, loss, augmentation strength; ~20-30 trials with short-epoch pruning via `MedianPruner`).
- Compare backbones: ResNet18 vs EfficientNet-B0 vs ConvNeXt-Tiny/Swin-Tiny (only if Colab time permits).
- Optional: self-supervised/remote-sensing pretrained weights (e.g., SatMAE/Prithvi/SSL4EO ResNet from Hugging Face or TorchGeo) as an upgrade over ImageNet weights.
- Save the best config to `configs/best.yaml`.

### Stage 11: Ensembling (`11_ensemble_blend.py`)
- Average 3 seeds of the best fusion model.
- Blend fusion CNN + tuned XGBoost/LightGBM predictions. Learn blend weights on validation predictions only (out-of-fold), never on test.
- **Check:** blended model beats the best single model on strict split, or document that it does not.

### Stage 12: Evaluation and explainability (`12_evaluate_explain.py`)
- Metrics: RMSE, MAE, R², Pearson r, category accuracy, within-1-category, per-category confusion matrix.
- Breakdowns: per station, per season (winter/summer/monsoon), per cloud-cover bin, per AQI category.
- Plots: predicted vs actual scatter, residuals by month, time series for 3 stations.
- Explainability: **Grad-CAM** on patches (image branch), **SHAP** for tabular features, and feature-importance for XGBoost.
- Uncertainty (optional): MC-dropout or 5-fold-ensemble spread -> show a +/- band in the app.
- Save everything to `outputs/report/` and generate `outputs/report/results.md`.

### Stage 13: Model export (`13_export_model.py`)
- Save the final model: `models/fusion_final.pt` (state_dict + config) and optionally `models/fusion_final.onnx`; also `models/xgb_final.json`, `models/scaler.pkl`, and `models/metadata.json` (feature order, band order, normalization stats, CPCB breakpoints, training date range, metrics, git hash).
- `src/aqi/inference.py` exposes `predict(patch, tabular_features) -> {pm25, aqi_category, uncertainty}`. The app **must** import this same function.
- Test: loading from disk reproduces the saved test predictions within 1e-4.
- Push the model to **Hugging Face Hub** (model repo) if the size allows (git LFS otherwise).

---

## 6. Evaluation Protocol Summary

| Protocol | Purpose | Headline? |
|---|---|---|
| Leave-station-out (5-fold GroupKFold) | Generalization to unseen locations | **Yes** |
| Temporal holdout (last ~20% dates) | Generalization to future time | **Yes** |
| Random split | Shows leakage gap | Reference only |

Always report mean +/- std across folds and seeds.

---

## 7. Web App Prototype

**Stack:** Streamlit (UI) + shared `src/aqi/inference.py`. FastAPI (`app/api.py`) is optional for `/predict`, `/health`, `/stations`; keep it only if demo needs a REST endpoint.

**Prototype data mode (default):** The app runs from precomputed samples in `app/assets/` (test-set patches + features + predictions) so it works without live Earth Engine access. Live mode (fetching the latest Sentinel/MODIS/ERA5 for a chosen station through EE) sits behind a config flag, with a clear note on satellite revisit/latency.

**Pages/tabs:**
1. **Home / Live Map:** folium map of Delhi-NCR stations, markers coloured by predicted AQI category, click for details.
2. **Predict:** choose station + date (or upload a patch + enter features) -> shows the satellite patch, predicted PM2.5, AQI category badge (CPCB colours), actual value if known, and uncertainty band.
3. **Explain:** Grad-CAM overlay on the patch + SHAP bar chart for the prediction.
4. **Trends:** predicted vs actual time series per station, with a seasonal view.
5. **Model Card:** architecture diagram, data sources, split protocol, metrics table, ablation chart, limitations.

**Quality requirements:** loading spinner, cached model (`st.cache_resource`), error handling for missing data, mobile-friendly layout, no secrets in the repo.

**Deployment:** Hugging Face Spaces (Streamlit SDK) with the model pulled from the Hub, or Render/Streamlit Community Cloud. Provide `app/requirements.txt` (CPU-only torch) and a Dockerfile. Verify the public URL works from a clean browser.

---

## 8. Colab Workflow

`notebooks/00_colab_setup.ipynb` must:
1. Mount Drive, set `PROJECT_DIR=/content/drive/MyDrive/aqi_project`.
2. `git clone` (or `git pull`) the repo into `/content/aqi-satellite`.
3. `pip install -r requirements-colab.txt`.
4. Authenticate Earth Engine; load API keys from Colab Secrets.
5. Confirm GPU (`nvidia-smi`).

Training notebooks only call `!python scripts/<n>_*.py --config configs/config.yaml`. Checkpoint every epoch to Drive and support `--resume`.

---

## 9. Timeline Guide (adjust to your deadline)

| Week | Stages |
|---|---|
| 1 | 1-4 (labels, satellite export, weather, merge) |
| 2 | 5-6 (splits, baselines), then 7 (image-only) |
| 3 | 8-9 (fusion, ablations) |
| 4 | 10-12 (tuning, ensembling, evaluation, explainability) |
| 5 | 13 + web app + deployment + report/README |

---

## 10. Final Deliverables Checklist

- [ ] `models/` with final model, scaler, metadata
- [ ] `outputs/report/results.md` with baselines, ablations, strict-split metrics
- [ ] Deployed web app URL + screenshots in README
- [ ] Colab notebooks that reproduce training end to end
- [ ] README: problem, data, method, results, limitations, how to run
- [ ] Tests pass (`pytest`)

---

## 11. Known Risks and Mitigations

| Risk | Mitigation |
|---|---|
| Sparse / limited label history for some stations | Use CPCB/Kaggle history as supplement; report per-station counts |
| Cloud/haze gaps in Sentinel-2 and MAIAC | Multi-day composites, valid-fraction filter, missing-indicator features |
| Image-only signal weak | Fusion with AOD + weather; present ablation honestly |
| Leakage inflating R² | Station-grouped and temporal splits only; unit tests |
| Colab disconnects / EE quotas | Resume manifests, checkpoints on Drive, batched exports |
| Doing too much | Priority order: baselines -> fusion -> ablations -> app. Optional items last |

---

## 12. Stage Prompts to Give Cursor

Use these one at a time (paste, review, run in Colab, then continue).

**Kickoff:**
> Read PLAN.md fully. Create the repo skeleton from Section 3, `configs/config.yaml`, `requirements*.txt`, `src/aqi/aqi_utils.py` (CPCB breakpoints + category conversion with unit tests), and `notebooks/00_colab_setup.ipynb`. Do not start Stage 1 yet. Summarize what you created.

**Stage prompts:**
> Implement Stage N from PLAN.md exactly as specified, including its acceptance check. Make the script resumable and config-driven. Add a short usage line to README. When finished, show me the command to run in Colab and what output to expect. Stop after this stage.

Replace N with 1, 2, 3... For Stages 7-8 add: "Write the PyTorch Dataset, model, and training loop; include a `--smoke-test` flag that trains on 64 samples for 1 epoch to verify the pipeline before the full run."

**App prompt:**
> Implement Section 7. Use `src/aqi/inference.py` for all predictions. Use precomputed samples in `app/assets/` for the default mode. Include all 5 tabs, CPCB colour badges, Grad-CAM and SHAP views, and a Model Card page that reads `outputs/report/results.md` and `models/metadata.json`. Provide a Dockerfile and HF Spaces deployment instructions.

---

## 13. Content for `.cursor/rules/project.mdc`

```
---
description: AQI from satellite imagery project rules
alwaysApply: true
---
- Follow PLAN.md. Work one stage at a time and stop after each acceptance check.
- Training runs on Google Colab; code lives in this repo. Colab notebooks only call scripts.
- No hardcoded paths; use configs/config.yaml. Big data lives on Google Drive.
- NEVER split randomly for headline metrics. Use leave-station-out and temporal splits. Fit scalers on train only.
- Fix seeds, log runs, make scripts resumable. Public datasets only; never fabricate labels.
- Report all metrics honestly, including weak results.
- The web app must call src/aqi/inference.py; do not duplicate model logic.
```
