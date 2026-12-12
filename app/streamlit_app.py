"""Streamlit UI — Delhi-NCR PM2.5 from satellite (PLAN.md §7)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

from aqi.app.assets import gradcam_images, load_manifest, load_sample_patch, report_figure, samples_dataframe
from aqi.app.badges import category_badge_html
from aqi.aqi_utils import pm25_to_category
from aqi.config import load_config
from aqi.inference import InferenceEngine, get_engine, predict

st.set_page_config(page_title="AQI Satellite — Delhi-NCR", layout="wide", page_icon="🛰️")


@st.cache_resource(show_spinner="Loading model…")
def cached_engine() -> InferenceEngine | None:
    try:
        return get_engine(str(ROOT / "configs" / "config.yaml"))
    except FileNotFoundError:
        return None
    except Exception as exc:
        st.warning(f"Model not loaded: {exc}")
        return None


@st.cache_data(show_spinner="Loading samples…")
def cached_manifest() -> dict:
    return load_manifest()


def tabular_for_inference(sample: dict, engine: InferenceEngine | None) -> dict:
    raw = dict(sample.get("tabular") or {})
    if engine is None:
        return raw
    return {c: float(raw.get(c, np.nan)) for c in engine.feature_cols}


def patch_rgb_for_display(patch: np.ndarray) -> np.ndarray:
    arr = np.asarray(patch, dtype=np.float32)
    if arr.shape[0] >= 3:
        rgb = arr[:3]
    else:
        rgb = np.repeat(arr[:1], 3, axis=0)
    rgb = np.transpose(rgb, (1, 2, 0))
    lo, hi = np.percentile(rgb, [2, 98])
    rgb = (rgb - lo) / max(float(hi - lo), 1e-6)
    return np.clip(rgb, 0, 1)


def render_map(df: pd.DataFrame, label_col: str) -> None:
    import folium
    from folium.plugins import MarkerCluster

    if df.empty or "lat" not in df.columns:
        st.warning("No station coordinates for map.")
        return
    center = [float(df["lat"].mean()), float(df["lon"].mean())]
    m = folium.Map(location=center, zoom_start=10, tiles="CartoDB positron")
    cluster = MarkerCluster().add_to(m)
    for _, row in df.iterrows():
        cat = pm25_to_category(max(0.0, float(row[label_col])))
        from aqi.aqi_utils import category_color

        color = category_color(cat)
        folium.CircleMarker(
            location=[float(row["lat"]), float(row["lon"])],
            radius=9,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.85,
            popup=f"{row.get('station_name', row.get('name', ''))}<br>{label_col}: {row[label_col]:.1f} µg/m³<br>{cat}",
        ).add_to(cluster)
    components.html(m._repr_html_(), height=520, scrolling=False)


def predict_with_inference(
    patch: np.ndarray,
    tabular: dict,
    engine: InferenceEngine | None,
    sample: dict,
) -> dict:
    if engine is not None:
        try:
            return predict(patch, tabular, config_path=str(ROOT / "configs" / "config.yaml"))
        except Exception as exc:
            st.error(f"Inference failed: {exc}")
    pred = float(sample.get("pred_blend", np.nan))
    return {
        "pm25": pred,
        "aqi_category": pm25_to_category(pred) if np.isfinite(pred) else "Moderate",
        "uncertainty": float(sample.get("uncertainty", 0.0)),
    }


def main() -> None:
    cfg = load_config(ROOT / "configs" / "config.yaml")
    app_cfg = cfg.get("app", {})
    live_ee = bool(app_cfg.get("live_earth_engine", False))
    use_assets = bool(app_cfg.get("use_precomputed_assets", True))

    st.title("AQI from Satellite Imagery")
    st.caption("Delhi-NCR PM₂.₅ — multimodal fusion (strict-split evaluation on held-out stations)")

    with st.sidebar:
        st.subheader("Data mode")
        if live_ee:
            st.warning(
                "Live Earth Engine mode is enabled in config but not wired in this prototype. "
                "Use precomputed assets or implement EE fetch behind `app.live_earth_engine`."
            )
        if use_assets:
            st.success("Precomputed test samples (`app/assets/`)")
        else:
            st.info("Upload mode — provide patch + tabular fields")
        engine = cached_engine()
        if engine is None:
            st.error("Exported model not found under `models/`. Run Stage 13 export.")
        else:
            st.caption(f"Features: {len(engine.feature_cols)}")

    try:
        manifest = cached_manifest()
        samples = samples_dataframe(manifest)
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    t_map, t_pred, t_explain, t_trends, t_card = st.tabs(
        ["Live Map", "Predict", "Explain", "Trends", "Model Card"]
    )

    with t_map:
        st.subheader("Station map (predicted category)")
        latest = (
            samples.sort_values("date")
            .groupby("station_id", as_index=False)
            .tail(1)
            .rename(columns={"pred_blend": "map_pm25"})
        )
        render_map(latest, "map_pm25")
        with st.expander("Sample table"):
            st.dataframe(samples[["station_id", "station_name", "date", "pm25_true", "pred_blend"]], use_container_width=True)

    with t_pred:
        st.subheader("Predict PM₂.₅")
        col_sel, col_view = st.columns([1, 2])
        with col_sel:
            options = samples.apply(
                lambda r: f"{r['station_name']} · {r['date']}", axis=1
            ).tolist()
            idx = st.selectbox("Test sample", range(len(options)), format_func=lambda i: options[i])
            sample = samples.iloc[idx].to_dict()
            run_live = st.button("Run model inference", type="primary")
            upload = st.file_uploader("Or upload patch (.npy)", type=["npy"])
        with col_view:
            try:
                if upload is not None:
                    patch = np.load(upload)
                    sample_use = {"tabular": {}, "pred_blend": np.nan, "uncertainty": 0.0}
                else:
                    patch = load_sample_patch(sample)
                    sample_use = sample
                st.image(patch_rgb_for_display(patch), caption="Satellite patch (RGB preview)", use_container_width=True)
            except FileNotFoundError as exc:
                st.error(f"Missing patch: {exc}")
                st.stop()

            tabular = tabular_for_inference(sample_use, engine)
            if run_live or upload is not None:
                with st.spinner("Predicting…"):
                    out = predict_with_inference(patch, tabular, engine, sample_use)
            else:
                out = predict_with_inference(patch, tabular, None, sample_use)

            pm25 = out["pm25"]
            unc = out.get("uncertainty") or 0.0
            st.markdown(category_badge_html(out["aqi_category"]), unsafe_allow_html=True)
            st.metric("Predicted PM₂.₅", f"{pm25:.1f} µg/m³", f"± {unc:.1f} (seed spread)")
            if "pm25_true" in sample and np.isfinite(float(sample["pm25_true"])):
                st.metric("Observed PM₂.₅ (test set)", f"{float(sample['pm25_true']):.1f} µg/m³")
            if live_ee:
                st.info("Live EE fetch would replace this patch when implemented.")

    with t_explain:
        st.subheader("Explainability")
        c1, c2 = st.columns(2)
        shap = report_figure("shap_summary.png")
        with c1:
            st.markdown("**Grad-CAM** (image branch)")
            cams = gradcam_images()
            if cams:
                st.image(str(cams[0]), use_container_width=True)
                if len(cams) > 1:
                    st.image(str(cams[1]), use_container_width=True)
            else:
                st.info("Run Stage 12 to generate `outputs/report/figures/gradcam/`.")
        with c2:
            st.markdown("**SHAP** (tabular / XGBoost)")
            if shap:
                st.image(str(shap), use_container_width=True)
            else:
                st.info("Run Stage 12 for `shap_summary.png`.")
            imp = ROOT / "outputs" / "report" / "xgboost_feature_importance.png"
            if imp.is_file():
                st.image(str(imp), use_container_width=True)

    with t_trends:
        st.subheader("Predicted vs observed trends")
        station_ids = samples["station_id"].astype(str).unique().tolist()
        sid = st.selectbox("Station", station_ids, format_func=lambda x: str(x))
        sub = samples[samples["station_id"].astype(str) == str(sid)].sort_values("date")
        if sub.empty:
            st.warning("No samples for station.")
        else:
            sub = sub.copy()
            sub["date"] = pd.to_datetime(sub["date"])
            fig = px.line(
                sub,
                x="date",
                y=["pm25_true", "pred_blend"],
                labels={"value": "PM₂.₅ µg/m³", "date": "Date", "variable": "Series"},
                title=f"Station {sid}",
            )
            st.plotly_chart(fig, use_container_width=True)
            sub["month"] = sub["date"].dt.month
            seasonal = sub.groupby("month", as_index=False)[["pm25_true", "pred_blend"]].mean()
            fig2 = px.bar(
                seasonal,
                x="month",
                y=["pm25_true", "pred_blend"],
                barmode="group",
                title="Seasonal mean by month",
            )
            st.plotly_chart(fig2, use_container_width=True)

    with t_card:
        st.subheader("Model card")
        meta_path = ROOT / "models" / "metadata.json"
        results_path = ROOT / "outputs" / "report" / "results.md"
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Architecture**")
            st.markdown(
                """
- **Image:** timm CNN backbone → embedding  
- **Tabular:** MLP on weather + satellite scalars  
- **Fusion:** concat → MLP → PM₂.₅ regression  
- **Ensemble:** 3-seed fusion mean + XGBoost + LightGBM blend (OOF weights)
                """
            )
            if meta_path.is_file():
                st.markdown("**Exported metadata**")
                st.code(meta_path.read_text(encoding="utf-8")[:4000], language="json")
            else:
                st.warning("Missing `models/metadata.json` (Stage 13).")
        with c2:
            st.markdown("**Data & protocol**")
            st.markdown(
                """
- Labels: OpenAQ / CPCB-aligned PM₂.₅ daily means  
- Imagery: Sentinel-2 + MODIS MAIAC (+ optional S5P)  
- Weather: ERA5-Land  
- Headline split: **leave-station-out** (5-fold); temporal holdout secondary
                """
            )
            abl = ROOT / "outputs" / "figures" / "ablations_rmse_bar.png"
            if abl.is_file():
                st.image(str(abl), caption="Ablation RMSE", use_container_width=True)

        st.divider()
        st.markdown("**Results report**")
        if results_path.is_file():
            st.markdown(results_path.read_text(encoding="utf-8"))
        else:
            st.info("Run Stage 12 to generate `outputs/report/results.md`.")


if __name__ == "__main__":
    main()