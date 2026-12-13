# Data sources

Document exact Earth Engine collection IDs, API versions, download dates, and label provenance here as each pipeline stage is implemented. See PLAN.md §4 for the intended sources (OpenAQ, CPCB/Kaggle, Sentinel-2, MODIS MAIAC, Sentinel-5P, ERA5).

## Ground truth — OpenAQ v3 (Stage 1)

| Field | Value |
|---|---|
| API | `https://api.openaq.org/v3` (`openaq.base_url` in config) |
| Auth | Header `X-API-Key` from env `OPENAQ_API_KEY` |
| Region filter | Delhi-NCR bbox + `iso=IN` (`region.bbox`, `openaq.iso`) |
| Endpoints | `GET /locations`, `GET /locations/{id}/sensors`, `GET /sensors/{id}/hours` |
| Targets | PM2.5 (`pm25`), NO2 (`no2`) hourly → daily mean with ≥18 valid hours/day |
| Cache | `data/labels/cache/openaq/*.json` when using `--resume` |

Record the download date and config date range in `outputs/figures/stage1_fetch_summary.json` after each fetch.

## Satellite features — Earth Engine (Stage 2)

| Product | GEE collection (config key) | Features |
|---|---|---|
| Sentinel-2 L2A | `satellite.sentinel2_collection` | Cloud-masked (QA60+SCL when QA60 present, else SCL-only) ±3-day median patch, bands B4,B3,B2 (+B8,B11) |
| MODIS MAIAC | `satellite.modis_maiac_collection` | `Optical_Depth_047`, `Optical_Depth_055` (5 km buffer mean) |
| Sentinel-5P OFFL L3 | `s5p_*_collection` | NO2, CO, absorbing aerosol index; valid fraction from native L3 mask (no qa_value) |

Patches: `{drive_root}/patches/{station_id}/{date}.npy`. Manifest: `export_manifest.csv` on Drive + `data/features/` copy.

## Weather — ERA5-Land + BLH (Stage 3)

| Source | Access | Variables |
|---|---|---|
| ERA5-Land daily | GEE `weather.era5_land_collection`, `reduceRegions` at stations | t2m, dewpoint, u/v wind, surface pressure, precipitation |
| BLH | CDS ERA5 single levels (`CDSAPI_KEY`, optional `cdsapi`+`xarray`) or Open-Meteo archive fallback | `blh` (m), `blh_source` column |

Calendar: `doy_sin`, `doy_cos`, `weekday`, `month`, `stubble_season` (Oct–Nov).