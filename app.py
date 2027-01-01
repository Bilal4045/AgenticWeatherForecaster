"""
app.py - AgentWeather Dashboard (Streamlit)

Presented as a 24-hour weather & air-quality report for Islamabad, backed by
Hopsworks Feature Store logs (forecast_ledger, agent_call_log, drift_log),
local model evaluation metrics (models/metrics.json), SHAP importances, and EDA.

Run locally:
    streamlit run app.py
"""
import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

TZ = "Asia/Karachi"
CITY = "Islamabad"
METRICS_JSON = Path("models/metrics.json")
EDA_DIR = Path("eda_output")
MODELS_DIR = Path("models")

METRIC_META = {
    "aqi": ("Air Quality Index (AQI)", "", "0–500 US AQI"),
    "temperature": ("Temperature", "°C", "2m air temperature"),
    "precipitation": ("Precipitation", "mm/h", "Expected rainfall"),
    "humidity": ("Humidity", "%", "Relative humidity"),
    "uv_index": ("UV Index", "", "Solar UV exposure"),
    "wind": ("Wind Speed", "km/h", "10m wind speed"),
}

EDA_CHARTS = [
    ("01_distributions.png", "Target Distributions"),
    ("02_timeseries_daily.png", "Daily Mean Time Series (2022–2026)"),
    ("03_daily_and_seasonal_cycles.png", "Daily & Seasonal Cycles"),
    ("04_aqi.png", "AQI Deep Dive & PM2.5 Relationship"),
    ("05_rain.png", "Precipitation & Monthly Rain Probability"),
    ("06_wind.png", "Wind Rose & Speed Distribution"),
    ("07_correlation_heatmap.png", "Feature Correlation Matrix"),
]

st.set_page_config(
    page_title=f"AgentWeather — {CITY}",
    page_icon="🌤️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ------------------------------- HELPERS ------------------------------------
def _compass(deg: float) -> str:
    dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    return dirs[int(((deg + 22.5) % 360) // 45)]


def _aqi_label(val: float) -> tuple[str, str]:
    if val >= 301:
        return "Hazardous", "🔴"
    if val >= 201:
        return "Very Unhealthy", "🟣"
    if val >= 151:
        return "Unhealthy", "🔴"
    if val >= 101:
        return "Sensitive Groups", "🟠"
    if val >= 51:
        return "Moderate", "🟡"
    return "Good", "🟢"


def _get_hopsworks_key() -> str | None:
    try:
        if "HOPSWORKS_API_KEY" in st.secrets:
            return str(st.secrets["HOPSWORKS_API_KEY"])
    except Exception:
        pass
    return os.getenv("HOPSWORKS_API_KEY")


@st.cache_data(ttl=300, show_spinner="Loading live forecasts & agent logs from Hopsworks...")
def load_hopsworks_logs() -> dict:
    """Read forecast_ledger, agent_call_log, and drift_log from Hopsworks."""
    out = {"connected": False, "error": "", "ledger": pd.DataFrame(),
           "calls": pd.DataFrame(), "drift": pd.DataFrame()}
    api_key = _get_hopsworks_key()
    if not api_key:
        out["error"] = "HOPSWORKS_API_KEY not found in Streamlit secrets or environment."
        return out

    try:
        import hopsworks
        os.environ["HOPSWORKS_API_KEY"] = api_key
        project = hopsworks.login()
        fs = project.get_feature_store()
        out["connected"] = True

        for key, fg_name in (
            ("ledger", "forecast_ledger"),
            ("calls", "agent_call_log"),
            ("drift", "drift_log"),
        ):
            try:
                fg = fs.get_feature_group(fg_name, version=1)
                df = fg.read(read_options={"arrow_flight_config": {"timeout": 180}})
                if not df.empty and "time" in df.columns:
                    df["time"] = pd.to_datetime(df["time"], utc=True)
                    df = df.sort_values("time")
                out[key] = df
            except Exception:
                out[key] = pd.DataFrame()
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
    return out


@st.cache_data(ttl=600)
def load_metrics() -> dict:
    if not METRICS_JSON.exists():
        return {}
    return json.loads(METRICS_JSON.read_text(encoding="utf-8"))


@st.cache_data(ttl=600)
def load_shap(metric: str) -> pd.DataFrame:
    path = MODELS_DIR / metric / "shap_importance.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, index_col=0)
    df.index.name = "feature"
    return df.reset_index()


def _extract_latest_state(ledger: pd.DataFrame, calls: pd.DataFrame) -> dict:
    """Pull latest state_json from forecast_ledger, falling back to agent_call_log."""
    state: dict = {}
    if not ledger.empty and "state_json" in ledger.columns:
        rows = ledger[ledger["state_json"].astype(str).str.len() > 2]
        if not rows.empty:
            try:
                state = json.loads(rows.iloc[-1]["state_json"])
            except Exception:
                state = {}

    if not state.get("weather_report") and not calls.empty:
        rep_rows = calls[calls["agent"] == "weather_report_agent"]
        if not rep_rows.empty:
            state["weather_report"] = str(rep_rows.iloc[-1]["response"])
            state["last_report_time"] = str(rep_rows.iloc[-1]["time"])

    if not state.get("last_alert_text") and not calls.empty:
        alert_rows = calls[calls["agent"] == "alert_agent"]
        if not alert_rows.empty:
            state["last_alert_text"] = str(alert_rows.iloc[-1]["response"])

    return state


# -------------------------------- SIDEBAR -----------------------------------
with st.sidebar:
    st.title("🌤️ AgentWeather")
    st.caption(f"24-Hour Multi-Metric Forecasting • **{CITY}**")
    st.markdown("---")
    if st.button("🔄 Refresh live data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.markdown("### Stack")
    st.markdown(
        "- **Data:** Open-Meteo Weather & Air Quality\n"
        "- **Store & Registry:** Hopsworks\n"
        "- **Models:** Prophet · LightGBM · Ridge · LSTM\n"
        "- **Agents:** LangGraph + Groq LLM\n"
        "- **Automation:** GitHub Actions (hourly / daily)"
    )

# ------------------------------ LOAD DATA -----------------------------------
hw = load_hopsworks_logs()
ledger = hw["ledger"]
calls = hw["calls"]
drift = hw["drift"]
metrics_data = load_metrics()
latest_state = _extract_latest_state(ledger, calls)

# -------------------------------- HEADER ------------------------------------
st.title(f"🌤️ {CITY} Weather & Air Quality Report")
st.caption("Agentic 24-hour-ahead multi-metric forecast powered by LangGraph, Hopsworks, and GitHub Actions")

if not hw["connected"]:
    st.info(
        f"Showing local analytics (live Hopsworks data unavailable: {hw['error']}). "
        "Add `HOPSWORKS_API_KEY` to `.env` or Streamlit Cloud secrets to enable live forecasts and logs."
    )

# --------------------------------- TABS -------------------------------------
tab_forecast, tab_agents, tab_models, tab_eda, tab_drift = st.tabs([
    "🌦️ Forecast & Report",
    "🤖 Agent Activity & Alerts",
    "📊 Models & SHAP",
    "🔬 EDA",
    "📉 Drift & Failures",
])

# ======================== TAB 1: FORECAST & REPORT ==========================
with tab_forecast:
    if ledger.empty:
        st.warning("No forecasts found in Hopsworks `forecast_ledger` yet. Run `python agents.py` to generate the first forecast.")
    else:
        latest_run_time = ledger["time"].max()
        latest_df = ledger[ledger["time"] == latest_run_time].copy()
        fc_map = latest_df.set_index("metric").to_dict(orient="index")

        tgt_utc = pd.to_datetime(latest_df["target_time"].iloc[0], utc=True)
        tgt_pkt = tgt_utc.tz_convert(TZ)
        issued_pkt = latest_run_time.tz_convert(TZ)
        st.markdown(
            f"**Forecast valid for:** `{tgt_pkt:%d %b %Y, %H:%M PKT}` &nbsp;|&nbsp; "
            f"**Issued:** `{issued_pkt:%d %b %Y, %H:%M PKT}`"
        )

        # Six metric cards (2 rows of 3)
        keys = list(METRIC_META.keys())
        for row_keys in (keys[:3], keys[3:]):
            cols = st.columns(3)
            for col, k in zip(cols, row_keys):
                title, unit, desc = METRIC_META[k]
                with col:
                    if k in fc_map:
                        val = float(fc_map[k]["forecast"])
                        model_name = fc_map[k].get("model", "—")
                        ver = fc_map[k].get("model_version", "—")
                        extra = ""
                        if k == "aqi":
                            lbl, icon = _aqi_label(val)
                            extra = f"{icon} {lbl}"
                        elif k == "precipitation" and "rain_probability" in fc_map:
                            rp = float(fc_map["rain_probability"]["forecast"]) * 100
                            extra = f"Rain chance: **{rp:.0f}%**"
                        elif k == "wind" and "wind_direction" in fc_map:
                            deg = float(fc_map["wind_direction"]["forecast"])
                            extra = f"Direction: **{deg:.0f}° ({_compass(deg)})**"
                        st.metric(
                            label=title,
                            value=f"{val:.1f} {unit}".strip(),
                            delta=None,
                            help=f"{desc} • Champion: {model_name} v{ver}",
                        )
                        if extra:
                            st.caption(extra)
                    else:
                        st.metric(label=title, value="—")

        st.markdown("---")
        # News-style weather report
        st.subheader("📰 Daily Weather Report")
        report_text = latest_state.get("weather_report", "").strip()
        if report_text:
            st.markdown(
                f"<div style='background:#f4f7fb;color:#1b263b;padding:18px 22px;"
                f"border-left:5px solid #3b7dd8;border-radius:8px;line-height:1.6;'>"
                f"{report_text.replace(chr(10), '<br>')}</div>",
                unsafe_allow_html=True,
            )
            if latest_state.get("last_report_time"):
                rep_ts = pd.to_datetime(latest_state["last_report_time"], utc=True).tz_convert(TZ)
                st.caption(f"Report generated: {rep_ts:%d %b %Y, %H:%M PKT}")
        else:
            st.info("No news-style weather report generated yet. Run `python agents.py --force-report`.")

        # Forecast history chart
        st.markdown("---")
        st.subheader("📈 Forecast History (Ledger)")
        hist_metric = st.selectbox("Select metric", keys, format_func=lambda k: METRIC_META[k][0])
        sub = ledger[ledger["metric"] == hist_metric].copy()
        if len(sub) > 1:
            sub["target_pkt"] = pd.to_datetime(sub["target_time"], utc=True).dt.tz_convert(TZ)
            fig = px.line(
                sub.sort_values("target_pkt"),
                x="target_pkt", y="forecast", markers=True,
                labels={"target_pkt": "Target Time (PKT)", "forecast": f"{METRIC_META[hist_metric][0]} {METRIC_META[hist_metric][1]}"},
                title=f"24h-Ahead Forecasts — {METRIC_META[hist_metric][0]}",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.caption("More hourly runs are needed to plot a forecast history trend.")

# ===================== TAB 2: AGENT ACTIVITY & ALERTS =======================
with tab_agents:
    st.subheader("🚨 Active Hazard Alerts")
    active_hazards = latest_state.get("active_hazards", [])
    if active_hazards:
        st.warning("Active hazards: " + "  |  ".join(f"**{h}**" for h in active_hazards))
    else:
        st.success("No active hazard thresholds currently triggered.")

    alert_text = latest_state.get("last_alert_text", "").strip()
    if alert_text:
        st.markdown("#### Latest Public Safety Alert")
        st.markdown(
            f"<div style='background:#fff5f5;color:#2b1111;padding:16px 20px;"
            f"border-left:5px solid #d9534f;border-radius:8px;line-height:1.55;'>"
            f"{alert_text.replace(chr(10), '<br>')}</div>",
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.subheader("🤖 Recent LLM Agent Calls")
    if calls.empty:
        st.info("No rows in `agent_call_log` yet.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        total_calls = len(calls)
        failed_calls = int((calls["status"] == "failed").sum())
        avg_ms = float(calls["latency_ms"].mean()) if "latency_ms" in calls.columns else 0.0
        c1.metric("Total Calls", total_calls)
        c2.metric("Successful", total_calls - failed_calls)
        c3.metric("Failed", failed_calls)
        c4.metric("Avg Latency", f"{avg_ms:.0f} ms")

        show_cols = [c for c in ("time", "agent", "model", "status", "latency_ms", "response", "error") if c in calls.columns]
        st.dataframe(
            calls.sort_values("time", ascending=False)[show_cols].head(50),
            use_container_width=True,
            hide_index=True,
        )

# ======================== TAB 3: MODELS & SHAP ==============================
with tab_models:
    st.subheader("🏆 Model Performance vs. 24h Naive Baseline (Test Set)")
    if not metrics_data:
        st.warning("`models/metrics.json` not found.")
    else:
        rows = []
        for metric_key in METRIC_META:
            info = metrics_data.get(metric_key)
            if not info:
                continue
            best = info["best_model"]
            for model_name, sc in info["scores"].items():
                rows.append({
                    "Metric": METRIC_META[metric_key][0],
                    "Model": model_name,
                    "Champion": "★" if model_name == best else "",
                    "Val RMSE": round(sc["val"]["rmse"], 3),
                    "Test RMSE": round(sc["test"]["rmse"], 3),
                    "Test MAE": round(sc["test"]["mae"], 3),
                    "Test R²": round(sc["test"]["r2"], 3),
                })
        mdf = pd.DataFrame(rows)
        sel_metric = st.selectbox(
            "Filter metric",
            ["All"] + [METRIC_META[k][0] for k in METRIC_META if k in metrics_data],
        )
        view_df = mdf if sel_metric == "All" else mdf[mdf["Metric"] == sel_metric]
        st.dataframe(view_df, use_container_width=True, hide_index=True)

        if sel_metric != "All":
            fig = px.bar(
                view_df, x="Model", y="Test RMSE", color="Model", text="Test RMSE",
                title=f"Test RMSE Comparison — {sel_metric}",
            )
            st.plotly_chart(fig, use_container_width=True)

        # Auxiliary metrics
        c_rp, c_wd = st.columns(2)
        with c_rp:
            if "rain_probability" in metrics_data:
                st.markdown("#### Rain Probability Classifier (Test)")
                st.json(metrics_data["rain_probability"])
        with c_wd:
            if "wind_direction" in metrics_data:
                st.markdown("#### Wind Direction Regressors (Test)")
                st.json(metrics_data["wind_direction"])

    st.markdown("---")
    st.subheader("🔍 SHAP Feature Importance")
    shap_metric = st.selectbox(
        "Explain metric",
        list(METRIC_META.keys()),
        format_func=lambda k: METRIC_META[k][0],
        key="shap_metric",
    )
    shap_df = load_shap(shap_metric)
    if shap_df.empty:
        st.info(f"No `shap_importance.csv` found for `{shap_metric}`.")
    else:
        top_n = st.slider("Top N features", 5, 30, 15)
        top_df = shap_df.head(top_n).sort_values("mean_abs_shap", ascending=True)
        fig = go.Figure(
            go.Bar(
                x=top_df["mean_abs_shap"],
                y=top_df["feature"],
                orientation="h",
                marker_color="#3b7dd8",
            )
        )
        fig.update_layout(
            title=f"Top {top_n} Features — {METRIC_META[shap_metric][0]} (Mean |SHAP|)",
            xaxis_title="Mean |SHAP value|",
            yaxis_title="Feature",
            height=460,
        )
        st.plotly_chart(fig, use_container_width=True)

# ============================ TAB 4: EDA ====================================
with tab_eda:
    st.subheader("🔬 Exploratory Data Analysis")
    found_any = False
    for filename, caption in EDA_CHARTS:
        img_path = EDA_DIR / filename
        if img_path.exists():
            found_any = True
            st.markdown(f"#### {caption}")
            st.image(str(img_path), use_container_width=True)
    if not found_any:
        st.info("No EDA PNG figures found in `eda_output/`. Run `python eda.py` to generate them.")

    summary_path = EDA_DIR / "summary.txt"
    if summary_path.exists():
        with st.expander("📄 Full EDA Statistical Summary (`eda_output/summary.txt`)"):
            st.code(summary_path.read_text(encoding="utf-8"), language="text")

# ====================== TAB 5: DRIFT & FAILURES =============================
with tab_drift:
    st.subheader("📉 Data & Model Drift Events")
    if drift.empty:
        st.success("No drift events logged yet in `drift_log`.")
    else:
        d1, d2, d3 = st.columns(3)
        d1.metric("Total Events", len(drift))
        d2.metric("Data Drift", int((drift["drift_type"] == "data_drift").sum()))
        d3.metric("Model Drift", int((drift["drift_type"] == "model_drift").sum()))
        st.dataframe(drift.sort_values("time", ascending=False), use_container_width=True, hide_index=True)

        fig = px.scatter(
            drift, x="time", y="score", color="drift_type", symbol="metric",
            title="Drift Scores Over Time",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("⚠️ Failed Agent Calls (Failure Log)")
    if calls.empty:
        st.info("No rows in `agent_call_log` yet.")
    else:
        fails = calls[calls["status"] == "failed"].sort_values("time", ascending=False)
        if fails.empty:
            st.success("Zero failed agent calls recorded.")
        else:
            show_cols = [c for c in ("time", "run_id", "agent", "model", "latency_ms", "error") if c in fails.columns]
            st.dataframe(fails[show_cols], use_container_width=True, hide_index=True)
