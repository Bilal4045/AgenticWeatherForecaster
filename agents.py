"""
agents.py - LangGraph agentic reasoning layer for AgentWeather.

Graph:
    forecast_agent -> alert_agent -> drift_agent -> (conditional) weather_report_agent

Follows all Section 6 rules:
  - One LangGraph graph, shared state saved in Hopsworks Forecast Ledger between runs.
  - Forecast Agent runs every hour after ingestion, followed by Alert and Drift agents.
  - Weather Report Agent runs daily and after any new alert.
  - Fixed hazard rules across ALL 6 metrics; Groq LLM with deterministic fallbacks.
  - Drift Agent checks BOTH Data drift (KS test) and Model drift (live error vs val RMSE),
    logs events, alerts team, and triggers train.yml via GitHub Actions workflow_dispatch.
  - All 3 logs stored in Hopsworks Feature Store:
      1. forecast_ledger (v1)
      2. agent_call_log  (v1)  -- failed calls form the failure log
      3. drift_log       (v1)

Usage:
    python agents.py
    python agents.py --force-report
"""
import argparse
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict

import hopsworks
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph
from scipy.stats import ks_2samp

from Backfill import CITY
from predict import make_forecast, recent_features
from trains_models import TARGETS

# ------------------------------- CONFIG -------------------------------------
TZ = "Asia/Karachi"
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
DAILY_REPORT_HOUR_PKT = 8          # Weather report runs daily at/after 08:00 PKT

# Feature Store log table names
FG_FORECAST_LEDGER = "forecast_ledger"
FG_AGENT_CALL_LOG = "agent_call_log"
FG_DRIFT_LOG = "drift_log"

# Drift thresholds
DATA_DRIFT_KS_THRESHOLD = 0.50     # KS statistic threshold on 7d live vs reference window
DATA_DRIFT_PVAL_THRESHOLD = 0.01   # statistical significance cutoff
DATA_DRIFT_MIN_FEATURES = 3        # require multiple drifted features before data-drift retrain
MODEL_DRIFT_RATIO_THRESHOLD = 1.50 # recent RMSE > 1.5x validation RMSE
REF_LOOKBACK_DAYS = int(os.getenv("REF_LOOKBACK_DAYS", "90"))  # reference window for data drift
LIVE_WINDOW_HOURS = 168            # 7-day window reduces autocorrelation / single-front noise
RETRAIN_COOLDOWN_HOURS = 24        # at most one drift-triggered retrain per 24h

# Key features monitored for data drift (excludes zero-inflated precipitation;
# precipitation model drift is still monitored in detect_model_drift)
DRIFT_FEATURES = [
    "us_aqi", "pm2_5", "temperature_2m",
    "relative_humidity_2m", "uv_index", "wind_speed_10m", "pressure_msl",
]

# Fixed hazard rules across ALL 6 metrics (value thresholds, severity)
HAZARD_RULES = {
    "aqi": [
        (301, "Hazardous", "Hazardous air quality"),
        (201, "Very Unhealthy", "Very unhealthy air quality"),
        (151, "Unhealthy", "Unhealthy air quality"),
        (101, "Elevated", "Unhealthy air quality for sensitive groups"),
    ],
    "temperature": [
        (42, "Extreme", "Extreme heat"),
        (38, "High", "Heat advisory"),
    ],
    "temperature_low": [
        (0, "Extreme", "Freezing temperature"),
        (2, "High", "Cold advisory"),
    ],
    "precipitation": [
        (25, "Extreme", "Severe heavy rainfall / flash-flood risk"),
        (10, "High", "Heavy rainfall"),
    ],
    "rain_probability": [
        (0.75, "Moderate", "High probability of rain"),
    ],
    "humidity": [
        (90, "Moderate", "Very high humidity / discomfort"),
    ],
    "humidity_low": [
        (15, "Moderate", "Very dry air"),
    ],
    "uv_index": [
        (11, "Extreme", "Extreme UV radiation"),
        (8, "High", "Very high UV radiation"),
    ],
    "wind": [
        (60, "Extreme", "Severe / gale-force winds"),
        (40, "High", "Strong wind gusts"),
    ],
}

METRICS_JSON = Path("models/metrics.json")

METRIC_UNITS = {
    "aqi": "US AQI",
    "temperature": "°C",
    "precipitation": "mm/h",
    "rain_probability": "%",
    "humidity": "%",
    "uv_index": "UV index",
    "wind": "km/h",
    "wind_direction": "°",
}


def _format_metric(key: str, val: float) -> str:
    """Format a forecast value with explicit units for prompts and fallbacks."""
    if key == "rain_probability":
        return f"{val * 100:.0f}%"
    unit = METRIC_UNITS.get(key, "")
    if unit in ("°C", "%", "°"):
        return f"{val:.2f}{unit}"
    return f"{val:.2f} {unit}".strip()


# ------------------------------ SHARED STATE --------------------------------
class AgentState(TypedDict):
    run_id: str
    run_time: str
    target_time: str
    city: str
    forecast: Dict[str, Any]
    hazards: List[Dict[str, Any]]
    new_alert: bool
    alert_text: str
    drift_events: List[Dict[str, Any]]
    drift_detected: bool
    retrain_triggered: bool
    should_write_report: bool
    weather_report: str
    last_report_time: Optional[str]
    last_retrain_time: Optional[str]
    prev_hazards: List[str]
    active_hazards: List[str]
    agent_calls: List[Dict[str, Any]]
    force_report: bool


# ------------------------- HOPSWORKS LOG HELPERS ----------------------------
def _get_or_create_fg(fs, name: str, description: str, primary_key: List[str], event_time: str):
    return fs.get_or_create_feature_group(
        name=name,
        version=1,
        description=description,
        primary_key=primary_key,
        event_time=event_time,
        time_travel_format="HUDI",
        stream=False,
    )


def save_forecast_ledger(fs, state: AgentState) -> None:
    fg = _get_or_create_fg(
        fs, FG_FORECAST_LEDGER,
        "AgentWeather forecast ledger and shared LangGraph state",
        primary_key=["city", "time", "metric"],
        event_time="time",
    )
    run_ts = pd.Timestamp(state["run_time"]).tz_convert("UTC")
    tgt_ts = pd.Timestamp(state["target_time"]).tz_convert("UTC")
    # Store compact state snapshot on the summary row so the next run & dashboard can resume it
    compact_state = json.dumps({
        "run_id": state["run_id"],
        "last_report_time": state.get("last_report_time"),
        "last_retrain_time": state.get("last_retrain_time"),
        "new_alert": state.get("new_alert", False),
        "active_hazards": state.get("active_hazards", []),
        "last_alert_text": (state.get("alert_text") or "")[:1500],
        "weather_report": (state.get("weather_report") or "")[:2000],
        "drift_detected": state.get("drift_detected", False),
        "retrain_triggered": state.get("retrain_triggered", False),
    })

    rows = []
    for metric, info in state["forecast"].items():
        rows.append({
            "city": state["city"],
            "time": run_ts,
            "target_time": tgt_ts,
            "run_id": state["run_id"],
            "metric": str(metric),
            "forecast": float(info["value"]),
            "model": str(info.get("model", "auxiliary")),
            "model_version": int(info.get("version", 0)),
            "state_json": compact_state if metric == "aqi" else "",
        })
    df = pd.DataFrame(rows)
    fg.insert(df, write_options={"wait_for_job": False})
    print(f"[ledger] Saved {len(df)} forecast rows ({state['run_time']} -> {state['target_time']})")


def load_last_state(fs) -> Dict[str, Any]:
    """Restore shared state metadata from the most recent Forecast Ledger entry."""
    try:
        fg = fs.get_feature_group(FG_FORECAST_LEDGER, version=1)
        df = fg.read(read_options={"arrow_flight_config": {"timeout": 300}})
        if df.empty:
            return {}
        df["time"] = pd.to_datetime(df["time"], utc=True)
        rows = df[df["state_json"].astype(str).str.len() > 2].sort_values("time")
        if rows.empty:
            return {}
        return json.loads(rows.iloc[-1]["state_json"])
    except Exception as e:
        print(f"[ledger] Could not load previous state (starting fresh): {e}")
        return {}


def save_agent_call_logs(fs, calls: List[Dict[str, Any]]) -> None:
    if not calls:
        return
    fg = _get_or_create_fg(
        fs, FG_AGENT_CALL_LOG,
        "LLM agent call log (failed calls form the failure log)",
        primary_key=["run_id", "call_id"],
        event_time="time",
    )
    df = pd.DataFrame(calls)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    fg.insert(df, write_options={"wait_for_job": False})
    n_fail = int((df["status"] == "failed").sum())
    print(f"[agent_call_log] Saved {len(df)} call(s) ({n_fail} failed)")


def save_drift_logs(fs, events: List[Dict[str, Any]]) -> None:
    if not events:
        return
    fg = _get_or_create_fg(
        fs, FG_DRIFT_LOG,
        "Data and model drift events",
        primary_key=["run_id", "event_id"],
        event_time="time",
    )
    df = pd.DataFrame(events)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    fg.insert(df, write_options={"wait_for_job": False})
    print(f"[drift_log] Saved {len(df)} drift event(s)")


# --------------------------- LLM HELPER (GROQ) ------------------------------
def call_groq(agent_name: str, run_id: str, system_prompt: str, user_prompt: str,
              fallback_text: str) -> tuple[str, Dict[str, Any]]:
    """Call Groq API with timing, status logging, and guaranteed fallback."""
    t0 = time.perf_counter()
    now_iso = pd.Timestamp.now(tz="UTC").isoformat()
    api_key = os.getenv("GROQ_API_KEY")
    status, error, response_text = "ok", "", ""

    try:
        if not api_key:
            raise RuntimeError("GROQ_API_KEY not set")
        from groq import Groq
        client = Groq(api_key=api_key, timeout=30.0)
        completion = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            max_tokens=600,
        )
        response_text = completion.choices[0].message.content.strip()
        if not response_text:
            raise RuntimeError("Empty LLM response")
    except Exception as e:
        status = "failed"
        error = f"{type(e).__name__}: {e}"
        response_text = fallback_text
        print(f"[{agent_name}] LLM failed ({error}); using fallback.")

    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    log_entry = {
        "call_id": str(uuid.uuid4())[:8],
        "run_id": run_id,
        "time": now_iso,
        "agent": agent_name,
        "model": GROQ_MODEL,
        "prompt": f"[SYSTEM]\n{system_prompt}\n\n[USER]\n{user_prompt}"[:4000],
        "response": response_text[:4000],
        "latency_ms": float(latency_ms),
        "status": status,
        "error": error[:1000],
    }
    return response_text, log_entry


# --------------------------- HAZARD RULE CHECKER ----------------------------
def check_hazards(forecast: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Deterministic hazard checks across ALL 6 metrics."""
    hazards: List[Dict[str, Any]] = []

    def _high_check(key: str, val: float):
        for threshold, severity, label in HAZARD_RULES[key]:
            if val >= threshold:
                hazards.append({"metric": key, "value": val, "threshold": threshold,
                                "severity": severity, "label": label})
                break

    def _low_check(key: str, metric_name: str, val: float):
        for threshold, severity, label in HAZARD_RULES[key]:
            if val <= threshold:
                hazards.append({"metric": metric_name, "value": val, "threshold": threshold,
                                "severity": severity, "label": label})
                break

    if "aqi" in forecast:
        _high_check("aqi", forecast["aqi"]["value"])
    if "temperature" in forecast:
        _high_check("temperature", forecast["temperature"]["value"])
        _low_check("temperature_low", "temperature", forecast["temperature"]["value"])
    if "precipitation" in forecast:
        _high_check("precipitation", forecast["precipitation"]["value"])
    if "rain_probability" in forecast:
        _high_check("rain_probability", forecast["rain_probability"]["value"])
    if "humidity" in forecast:
        _high_check("humidity", forecast["humidity"]["value"])
        _low_check("humidity_low", "humidity", forecast["humidity"]["value"])
    if "uv_index" in forecast:
        _high_check("uv_index", forecast["uv_index"]["value"])
    if "wind" in forecast:
        _high_check("wind", forecast["wind"]["value"])

    return hazards


def _make_error_log(agent_name: str, run_id: str, error: Exception) -> Dict[str, Any]:
    """Build a failure log entry for non-LLM agent errors."""
    return {
        "call_id": str(uuid.uuid4())[:8],
        "run_id": run_id,
        "time": pd.Timestamp.now(tz="UTC").isoformat(),
        "agent": agent_name,
        "model": "system",
        "prompt": "",
        "response": "",
        "latency_ms": 0.0,
        "status": "failed",
        "error": f"{type(error).__name__}: {error}"[:1000],
    }


# ---------------------- GITHUB ACTIONS RETRAIN TRIGGER ----------------------
def trigger_retrain(reason: str) -> str:
    """Trigger training workflow via GitHub Actions workflow_dispatch API."""
    token = os.getenv("GITHUB_TOKEN")
    repo = os.getenv("GITHUB_REPOSITORY")
    workflow = os.getenv("TRAIN_WORKFLOW", "train.yml").strip() or "train.yml"
    if not token or not repo:
        print(f"[drift_agent] GITHUB_TOKEN/GITHUB_REPOSITORY not set; cannot dispatch {workflow}")
        return "alert_only_missing_github_token"

    url = f"https://api.github.com/repos/{repo}/actions/workflows/{workflow}/dispatches"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
    }
    try:
        r = requests.post(url, headers=headers, json={"ref": "main"}, timeout=20)
        if r.status_code == 204:
            print(f"[drift_agent] Triggered {workflow} retrain ({reason})")
            return "retrain_triggered"
        print(f"[drift_agent] Dispatch failed: HTTP {r.status_code} {r.text}")
        return f"dispatch_failed_http_{r.status_code}"
    except Exception as e:
        print(f"[drift_agent] Dispatch error: {e}")
        return f"dispatch_error_{type(e).__name__}"


def notify_team_drift(events: List[Dict[str, Any]], action: str) -> None:
    """Send optional webhook notification to the team when drift crosses threshold."""
    webhook = os.getenv("DRIFT_WEBHOOK_URL", "").strip()
    if not webhook:
        print("[drift_agent] DRIFT_WEBHOOK_URL not set; skipping external team notification.")
        return
    summary = "\n".join(
        f"- {e['metric']} ({e['drift_type']}): score={e['score']} >= threshold={e['threshold']}"
        for e in events
    )
    text = f"AgentWeather Drift Alert ({len(events)} event(s), action={action}):\n{summary}"
    try:
        requests.post(webhook, json={"text": text, "content": text}, timeout=15)
        print("[drift_agent] Team drift notification sent.")
    except Exception as e:
        print(f"[drift_agent] Team webhook notification failed: {e}")


# ---------------------------- DRIFT DETECTORS -------------------------------
def detect_data_drift(fs, run_id: str, now_iso: str) -> List[Dict[str, Any]]:
    """Compare recent live features vs historical reference window via KS test."""
    events: List[Dict[str, Any]] = []
    try:
        fv = fs.get_feature_view("weather_forecast_fv", version=1)
        now = pd.Timestamp.now(tz="UTC")
        ref_start = (now - pd.Timedelta(days=REF_LOOKBACK_DAYS)).strftime("%Y-%m-%d %H:%M:%S")
        df = fv.get_batch_data(
            start_time=ref_start,
            read_options={"arrow_flight_config": {"timeout": 600}},
        )
        df["time"] = pd.to_datetime(df["time"], utc=True)
        df = df.set_index("time").sort_index()
        cutoff = now - pd.Timedelta(hours=LIVE_WINDOW_HOURS)
        live, ref = df[df.index >= cutoff], df[df.index < cutoff]
        if len(live) < 12 or len(ref) < 200:
            print("[drift_agent] Not enough rows for KS data drift test.")
            return events

        for col in DRIFT_FEATURES:
            if col not in df.columns:
                continue
            r_vals = ref[col].dropna().values
            l_vals = live[col].dropna().values
            if len(r_vals) < 100 or len(l_vals) < 12:
                continue
            stat, pval = ks_2samp(r_vals, l_vals)
            if stat >= DATA_DRIFT_KS_THRESHOLD and pval < DATA_DRIFT_PVAL_THRESHOLD:
                events.append({
                    "event_id": str(uuid.uuid4())[:8],
                    "run_id": run_id,
                    "time": now_iso,
                    "metric": col,
                    "drift_type": "data_drift",
                    "score": float(round(stat, 4)),
                    "threshold": float(DATA_DRIFT_KS_THRESHOLD),
                    "action_taken": "pending",
                })
    except Exception as e:
        print(f"[drift_agent] Data drift check error: {e}")
    return events


def _validation_rmse_map(registry) -> Dict[str, float]:
    """Read usual validation RMSE per metric from local metrics.json or registry fallback."""
    out: Dict[str, float] = {}
    if METRICS_JSON.exists():
        report = json.loads(METRICS_JSON.read_text())
        for name in TARGETS:
            if name in report:
                best = report[name]["best_model"]
                out[name] = float(report[name]["scores"][best]["val"]["rmse"])
        return out
    for name in TARGETS:
        try:
            model = max(registry.get_models(f"agentweather_{name}"), key=lambda m: m.version)
            m = model.training_metrics or {}
            if "val_rmse" in m:
                out[name] = float(m["val_rmse"])
            elif "rmse" in m:
                out[name] = float(m["rmse"])
        except Exception:
            pass
    return out


def detect_model_drift(fs, registry, run_id: str, now_iso: str) -> List[Dict[str, Any]]:
    """Compare recent realized forecast RMSE (from Forecast Ledger) vs validation RMSE."""
    events: List[Dict[str, Any]] = []
    val_rmses = _validation_rmse_map(registry)
    if not val_rmses:
        print("[drift_agent] No validation RMSE baseline found; skipping model drift.")
        return events

    try:
        fg = fs.get_feature_group(FG_FORECAST_LEDGER, version=1)
        ledger = fg.read(read_options={"arrow_flight_config": {"timeout": 300}})
        if ledger.empty:
            return events
        ledger["target_time"] = pd.to_datetime(ledger["target_time"], utc=True).dt.floor("h")
        now = pd.Timestamp.now(tz="UTC")
        matured = ledger[ledger["target_time"] <= now]
        if matured.empty:
            return events

        actuals = recent_features(fs)
        actuals.index = actuals.index.floor("h")

        for metric, col in TARGETS.items():
            if metric not in val_rmses or col not in actuals.columns:
                continue
            sub = matured[matured["metric"] == metric].copy()
            sub["actual"] = sub["target_time"].map(actuals[col])
            sub = sub.dropna(subset=["actual"])
            if len(sub) < 12:
                continue
            recent_rmse = float(np.sqrt(np.mean((sub["forecast"] - sub["actual"]) ** 2)))
            baseline = max(val_rmses[metric], 1e-6)
            ratio = recent_rmse / baseline
            if ratio >= MODEL_DRIFT_RATIO_THRESHOLD:
                events.append({
                    "event_id": str(uuid.uuid4())[:8],
                    "run_id": run_id,
                    "time": now_iso,
                    "metric": metric,
                    "drift_type": "model_drift",
                    "score": float(round(ratio, 4)),
                    "threshold": float(MODEL_DRIFT_RATIO_THRESHOLD),
                    "action_taken": "pending",
                })
    except Exception as e:
        print(f"[drift_agent] Model drift check skipped/error: {e}")
    return events


# ----------------------------- LANGGRAPH NODES ------------------------------
def build_graph(fs, registry):
    def forecast_node(state: AgentState) -> AgentState:
        data = recent_features(fs)
        last = data.index[-1]
        target_time = (last + pd.Timedelta(hours=24)).isoformat()
        forecast = make_forecast(data, registry)

        state["forecast"] = forecast
        state["run_time"] = pd.Timestamp.now(tz="UTC").isoformat()
        state["target_time"] = target_time
        state["city"] = CITY
        print(f"[forecast_agent] Generated 24h forecast for {target_time}")
        return state

    def alert_node(state: AgentState) -> AgentState:
        hazards = check_hazards(state["forecast"])
        state["hazards"] = hazards
        curr_keys = sorted({f"{h['metric']}:{h['severity']}" for h in hazards})
        prev_keys = set(state.get("prev_hazards", []))
        new_keys = set(curr_keys) - prev_keys

        state["active_hazards"] = curr_keys
        state["new_alert"] = len(new_keys) > 0

        if not hazards:
            state["alert_text"] = ""
            print("[alert_agent] No hazards triggered.")
            return state

        if not state["new_alert"]:
            print(f"[alert_agent] Continuing hazard(s) {curr_keys}; skipping duplicate LLM alert.")
            return state

        lines = [
            f"- {h['metric']} = {_format_metric(h['metric'], h['value'])} ({h['severity']}: {h['label']})"
            for h in hazards
        ]
        fallback = (
            f"WEATHER ALERT for {state['city']} ({state['target_time']}):\n"
            + "\n".join(lines)
            + "\n\nGeneral public: Stay informed and limit exposure.\n"
            + "Sensitive groups: Take extra precautions and keep necessary medication nearby.\n"
            + "Outdoor workers: Adjust schedules, hydrate, and use protective gear."
        )
        system_prompt = (
            "You are a concise public safety weather alert writer. "
            "Given triggered forecast hazards, write separate actionable guidance for: "
            "(1) General public, (2) Sensitive groups, (3) Outdoor workers."
        )
        user_prompt = (
            f"City: {state['city']}\nTarget time (UTC): {state['target_time']}\n"
            f"Triggered hazards:\n" + "\n".join(lines)
        )
        text, call_log = call_groq("alert_agent", state["run_id"], system_prompt, user_prompt, fallback)
        state["alert_text"] = text
        state["agent_calls"].append(call_log)
        return state

    def drift_node(state: AgentState) -> AgentState:
        now_iso = pd.Timestamp.now(tz="UTC").isoformat()
        events = (
            detect_data_drift(fs, state["run_id"], now_iso)
            + detect_model_drift(fs, registry, state["run_id"], now_iso)
        )
        state["drift_events"] = events
        state["drift_detected"] = len(events) > 0
        state["retrain_triggered"] = False

        if events:
            model_events = [e for e in events if e["drift_type"] == "model_drift"]
            data_events = [e for e in events if e["drift_type"] == "data_drift"]
            should_retrain = bool(model_events) or (len(data_events) >= DATA_DRIFT_MIN_FEATURES)

            last_ret = state.get("last_retrain_time")
            hours_since_retrain = (
                (pd.Timestamp.now(tz="UTC") - pd.Timestamp(last_ret).tz_convert("UTC")).total_seconds() / 3600
                if last_ret else 999.0
            )
            in_cooldown = hours_since_retrain < RETRAIN_COOLDOWN_HOURS

            if not should_retrain:
                action = "warning_only_mild_data_drift"
            elif in_cooldown:
                action = f"skipped_retrain_cooldown_{hours_since_retrain:.1f}h"
            else:
                action = trigger_retrain(f"{len(events)} drift event(s)")
                if action == "retrain_triggered":
                    state["last_retrain_time"] = now_iso
                    state["retrain_triggered"] = True

            for ev in events:
                ev["action_taken"] = action
            if should_retrain and not in_cooldown:
                notify_team_drift(events, action)
            print(f"[drift_agent] DRIFT DETECTED ({len(events)} events: "
                  f"{len(data_events)} data, {len(model_events)} model) -> action={action}")
        else:
            print("[drift_agent] No data or model drift detected.")

        # Decide whether Weather Report Agent should run now:
        #   - always if a new alert triggered
        #   - or --force-report
        #   - or daily (no report written in the last 20h & local hour >= DAILY_REPORT_HOUR_PKT)
        now_pkt = pd.Timestamp.now(tz=TZ)
        last_rep = state.get("last_report_time")
        hours_since = (
            (pd.Timestamp.now(tz="UTC") - pd.Timestamp(last_rep).tz_convert("UTC")).total_seconds() / 3600
            if last_rep else 999.0
        )
        daily_due = (hours_since >= 20.0) and (now_pkt.hour >= DAILY_REPORT_HOUR_PKT)
        state["should_write_report"] = bool(state["new_alert"] or daily_due or state["force_report"])
        return state

    def weather_report_node(state: AgentState) -> AgentState:
        fc = state["forecast"]
        tgt_pkt = pd.Timestamp(state["target_time"]).tz_convert(TZ).strftime("%d %b %Y, %H:%M PKT")
        summary = "\n".join(f"- {k}: {_format_metric(k, v['value'])}" for k, v in fc.items())
        alert_block = state["alert_text"] or "No active weather alerts."

        fallback = (
            f"AgentWeather Report — {state['city']} ({tgt_pkt})\n"
            f"Over the next 24 hours, forecast conditions are:\n{summary}\n\n"
            f"Alerts: {alert_block}"
        )
        system_prompt = (
            "You are a TV weather presenter. Write one clear, engaging, news-style "
            "24-hour weather and air-quality report from the provided forecast and alerts. "
            "Use the exact values and units provided (do not convert units or invent highs/lows "
            "that are not given). Keep it accurate and under 180 words."
        )
        user_prompt = (
            f"City: {state['city']}\nForecast valid for: {tgt_pkt}\n"
            f"Forecast values:\n{summary}\n\nActive alert:\n{alert_block}"
        )
        report, call_log = call_groq(
            "weather_report_agent", state["run_id"], system_prompt, user_prompt, fallback
        )
        state["weather_report"] = report
        state["last_report_time"] = pd.Timestamp.now(tz="UTC").isoformat()
        state["agent_calls"].append(call_log)
        print("[weather_report_agent] Report generated.")
        return state

    def route_after_drift(state: AgentState) -> str:
        return "weather_report_agent" if state["should_write_report"] else END

    graph = StateGraph(AgentState)
    graph.add_node("forecast_agent", forecast_node)
    graph.add_node("alert_agent", alert_node)
    graph.add_node("drift_agent", drift_node)
    graph.add_node("weather_report_agent", weather_report_node)

    graph.add_edge(START, "forecast_agent")
    graph.add_edge("forecast_agent", "alert_agent")
    graph.add_edge("alert_agent", "drift_agent")
    graph.add_conditional_edges("drift_agent", route_after_drift, {
        "weather_report_agent": "weather_report_agent",
        END: END,
    })
    graph.add_edge("weather_report_agent", END)
    return graph.compile()


# ----------------------------------- MAIN -----------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force-report", action="store_true",
                    help="Generate the news-style weather report even if daily schedule not due")
    args = ap.parse_args()

    load_dotenv()
    project = hopsworks.login()
    fs = project.get_feature_store()
    registry = project.get_model_registry()

    prev = load_last_state(fs)
    initial_state: AgentState = {
        "run_id": str(uuid.uuid4())[:12],
        "run_time": pd.Timestamp.now(tz="UTC").isoformat(),
        "target_time": "",
        "city": CITY,
        "forecast": {},
        "hazards": [],
        "new_alert": False,
        "alert_text": prev.get("last_alert_text", ""),
        "drift_events": [],
        "drift_detected": False,
        "retrain_triggered": False,
        "should_write_report": False,
        "weather_report": prev.get("weather_report", ""),
        "last_report_time": prev.get("last_report_time"),
        "last_retrain_time": prev.get("last_retrain_time"),
        "prev_hazards": prev.get("active_hazards", []),
        "active_hazards": [],
        "agent_calls": [],
        "force_report": args.force_report,
    }

    app = build_graph(fs, registry)
    try:
        final_state = app.invoke(initial_state)
    except Exception as e:
        save_agent_call_logs(fs, [_make_error_log("langgraph_pipeline", initial_state["run_id"], e)])
        raise

    # Persist all 3 required Feature Store logs
    save_forecast_ledger(fs, final_state)
    save_agent_call_logs(fs, final_state["agent_calls"])
    save_drift_logs(fs, final_state["drift_events"])

    print(f"\n=== AgentWeather run {final_state['run_id']} complete ===")
    print(f"Hazards: {len(final_state['hazards'])} | Drift events: {len(final_state['drift_events'])} | "
          f"Retrain triggered: {final_state['retrain_triggered']}")
    if final_state["weather_report"]:
        print("\n--- Weather Report ---\n" + final_state["weather_report"])


if __name__ == "__main__":
    main()