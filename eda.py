"""
eda.py - Step 3: Exploratory Data Analysis for the 6 target metrics.

Reads data/clean_<city>.parquet (made by backfill.py) and writes:
  eda_output/*.png        figures (use them in your report and dashboard)
  eda_output/summary.txt  all printed numbers

Run:
    pip install matplotlib
    python eda.py
"""
import os

import matplotlib
matplotlib.use("Agg")                       # save figures without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from Backfill import load_clean

OUT = "eda_output"
TZ = "Asia/Karachi"                         # Lahore / Islamabad local time (UTC+5)
RAIN_THRESHOLD = 0.1                        # mm/h: above this = "rain"

TARGETS = {
    "us_aqi": "AQI",
    "temperature_2m": "Temperature (°C)",
    "precipitation": "Precipitation (mm/h)",
    "relative_humidity_2m": "Humidity (%)",
    "uv_index": "UV index",
    "wind_speed_10m": "Wind speed (km/h)",
}
AQI_BINS = [0, 50, 100, 150, 200, 300, 10000]
AQI_LABELS = ["Good", "Moderate", "Sensitive", "Unhealthy", "Very unhealthy", "Hazardous"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

LINES = []


def log(*parts):
    s = " ".join(str(p) for p in parts)
    print(s)
    LINES.append(s)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}.png", dpi=110)
    plt.close(fig)
    log(f"  [saved] {OUT}/{name}.png")


def title(t):
    log("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70)


# ------------------------------ 1. OVERVIEW ---------------------------------
def overview(d):
    title("1. DATASET OVERVIEW")
    log(f"rows: {len(d)} | columns: {d.shape[1]}")
    log(f"local time range: {d.index.min()}  ->  {d.index.max()}")
    log(f"years covered: {(d.index.max() - d.index.min()).days / 365.25:.2f}")
    full = pd.date_range(d.index.min(), d.index.max(), freq="h")
    log(f"missing hours in timeline: {len(full.difference(d.index))}")
    log(f"missing values: {int(d.isna().sum().sum())}")


# --------------------------- 2. TARGET STATISTICS ---------------------------
def target_stats(d):
    title("2. TARGET STATISTICS")
    rows = []
    for c in TARGETS:
        s = d[c]
        q1, q3 = s.quantile([.25, .75])
        iqr = q3 - q1
        out = ((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).mean() * 100
        rows.append({"metric": c, "mean": s.mean(), "std": s.std(), "min": s.min(),
                     "median": s.median(), "max": s.max(), "skew": s.skew(),
                     "outliers_%": out, "zeros_%": (s == 0).mean() * 100})
    log(pd.DataFrame(rows).set_index("metric").round(2).to_string())
    log("\nHow to read: skew far from 0 = long tail (precipitation, AQI); "
        "zeros_% high = many hours with nothing (precipitation, UV at night).")


# ------------------------------ 3. DISTRIBUTIONS ----------------------------
def plot_distributions(d):
    title("3. DISTRIBUTIONS")
    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    for ax, (c, label) in zip(axes.ravel(), TARGETS.items()):
        ax.hist(d[c], bins=60, color="#3b7dd8")
        ax.set_title(label)
        if c == "precipitation":
            ax.set_yscale("log")
            ax.set_title(label + " (log y-axis)")
    save(fig, "01_distributions")


# ------------------------------ 4. TIME SERIES ------------------------------
def plot_timeseries(d):
    title("4. TRENDS OVER TIME (daily mean)")
    daily = d[list(TARGETS)].resample("D").mean()
    fig, axes = plt.subplots(6, 1, figsize=(14, 14), sharex=True)
    for ax, (c, label) in zip(axes, TARGETS.items()):
        ax.plot(daily.index, daily[c], lw=.8, color="#3b7dd8")
        ax.set_ylabel(label, fontsize=8)
    save(fig, "02_timeseries_daily")


# ----------------------------- 5. DAILY / SEASONAL --------------------------
def plot_cycles(d):
    title("5. DAILY AND SEASONAL PATTERNS")
    hour = d.groupby(d.index.hour)[list(TARGETS)].mean()
    month = d.groupby(d.index.month)[list(TARGETS)].mean()
    fig, axes = plt.subplots(6, 2, figsize=(13, 16))
    for i, (c, label) in enumerate(TARGETS.items()):
        axes[i, 0].plot(hour.index, hour[c], marker="o", ms=3, color="#d8703b")
        axes[i, 0].set_ylabel(label, fontsize=8)
        axes[i, 1].bar(month.index, month[c], color="#3b7dd8")
        axes[i, 1].set_xticks(range(1, 13)); axes[i, 1].set_xticklabels(MONTHS, fontsize=7)
    axes[0, 0].set_title("Average by local hour of day")
    axes[0, 1].set_title("Average by month")
    save(fig, "03_daily_and_seasonal_cycles")

    log("\nPeak local hour per metric:")
    log(hour.idxmax().rename("peak_hour").to_frame().T.to_string())
    log("\nHighest / lowest month per metric:")
    log(pd.DataFrame({"highest": month.idxmax().map(lambda m: MONTHS[m - 1]),
                      "lowest": month.idxmin().map(lambda m: MONTHS[m - 1])}).T.to_string())


# --------------------------------- 6. AQI -----------------------------------
def aqi_section(d):
    title("6. AQI DEEP DIVE")
    cat = pd.cut(d["us_aqi"], AQI_BINS, labels=AQI_LABELS, right=True)
    share = (cat.value_counts(normalize=True).reindex(AQI_LABELS) * 100).round(1)
    log("Share of hours per AQI category (%):")
    log(share.to_string())
    log(f"\nhours with AQI > 500 (beyond official scale): {(d['us_aqi'] > 500).sum()}")

    pivot = d.pivot_table(index=d.index.month, columns=d.index.year, values="us_aqi", aggfunc="mean")
    log("\nMonthly mean AQI per year (shows the winter smog season and year-to-year change):")
    pivot.index = [MONTHS[m - 1] for m in pivot.index]
    log(pivot.round(0).to_string())

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    share.plot(kind="bar", ax=axes[0], color="#c0392b"); axes[0].set_title("% of hours per AQI category")
    pivot.plot(ax=axes[1], marker="o", ms=3); axes[1].set_title("Monthly mean AQI by year")
    axes[2].scatter(d["pm2_5"], d["us_aqi"], s=2, alpha=.2)
    axes[2].set_xlabel("PM2.5"); axes[2].set_ylabel("AQI"); axes[2].set_title("AQI vs PM2.5")
    save(fig, "04_aqi")


# --------------------------------- 7. RAIN ----------------------------------
def rain_section(d):
    title("7. PRECIPITATION AND RAIN PROBABILITY")
    p = d["precipitation"]
    rain = (p > RAIN_THRESHOLD)
    log(f"dry hours (<= {RAIN_THRESHOLD} mm): {100 * (1 - rain.mean()):.1f}%  |  rainy hours: {100 * rain.mean():.1f}%")
    log(f"rainy days (any hour > {RAIN_THRESHOLD} mm): {100 * rain.resample('D').max().mean():.1f}% of days")
    log(f"heaviest hour: {p.max():.1f} mm | heaviest day: {p.resample('D').sum().max():.1f} mm")
    by_month = (rain.groupby(d.index.month).mean() * 100).round(1)
    by_month.index = [MONTHS[m - 1] for m in by_month.index]
    log("\n% rainy hours by month:")
    log(by_month.to_frame("rainy_%").T.to_string())

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    by_month.plot(kind="bar", ax=axes[0], color="#2e86c1"); axes[0].set_title("% rainy hours by month")
    p[p > RAIN_THRESHOLD].hist(bins=50, ax=axes[1], color="#2e86c1")
    axes[1].set_yscale("log"); axes[1].set_title("Rain intensity (rainy hours only, log y)")
    save(fig, "05_rain")


# --------------------------------- 8. WIND ----------------------------------
def wind_section(d):
    title("8. WIND")
    log(f"mean speed {d['wind_speed_10m'].mean():.1f} km/h | calm hours (<2 km/h): "
        f"{100 * (d['wind_speed_10m'] < 2).mean():.1f}%")
    sectors = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    idx = (((d["wind_direction_10m"] + 22.5) % 360) // 45).astype(int)
    share = (idx.map(dict(enumerate(sectors))).value_counts(normalize=True).reindex(sectors) * 100).round(1)
    log("\nShare of hours wind blows FROM each direction (%):")
    log(share.to_frame("share_%").T.to_string())

    fig = plt.figure(figsize=(11, 4.5))
    ax = fig.add_subplot(1, 2, 1, projection="polar")
    ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
    counts, edges = np.histogram(np.deg2rad(d["wind_direction_10m"]), bins=16, range=(0, 2 * np.pi))
    ax.bar(edges[:-1], counts, width=2 * np.pi / 16, align="edge", color="#27ae60")
    ax.set_title("Wind rose (direction wind comes from)")
    ax2 = fig.add_subplot(1, 2, 2)
    d["wind_speed_10m"].hist(bins=50, ax=ax2, color="#27ae60"); ax2.set_title("Wind speed (km/h)")
    save(fig, "06_wind")


# ------------------------------- 9. CORRELATIONS ----------------------------
def correlations(d):
    title("9. CORRELATIONS")
    cols = [c for c in d.select_dtypes("number").columns if c not in ("rain", "n_imputed")]
    corr = d[cols].corr()
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=90, fontsize=7)
    ax.set_yticks(range(len(cols))); ax.set_yticklabels(cols, fontsize=7)
    fig.colorbar(im); ax.set_title("Correlation matrix")
    save(fig, "07_correlation_heatmap")

    for c in TARGETS:
        top = corr[c].drop(c).abs().sort_values(ascending=False).head(5)
        log(f"\n{c}: strongest relationships")
        log("  " + ", ".join(f"{k} ({corr.loc[k, c]:+.2f})" for k in top.index))


# ------------------------ 10. AUTOCORRELATION + BASELINE --------------------
def memory_and_baseline(d):
    title("10. MEMORY (AUTOCORRELATION) AND NAIVE BASELINE")
    lags = [1, 3, 6, 12, 24, 48, 168]
    ac = pd.DataFrame({c: [d[c].autocorr(l) for l in lags] for c in TARGETS}, index=[f"{l}h" for l in lags])
    log("Autocorrelation (how much the value now resembles the value L hours ago):")
    log(ac.round(2).to_string())

    rows = []
    for c in TARGETS:
        y, p = d[c], d[c].shift(24)                    # naive: same value 24h ago
        m = y.notna() & p.notna()
        err = (y[m] - p[m])
        rows.append({"metric": c, "RMSE": np.sqrt((err ** 2).mean()), "MAE": err.abs().mean(),
                     "R2": 1 - (err ** 2).sum() / ((y[m] - y[m].mean()) ** 2).sum()})
    log("\nNAIVE BASELINE (predict 'value from 24 hours ago') - your models must beat these:")
    log(pd.DataFrame(rows).set_index("metric").round(3).to_string())

    r = (d["precipitation"] > RAIN_THRESHOLD)
    acc = (r == r.shift(24)).iloc[24:].mean() * 100
    log(f"\nRain yes/no naive accuracy: {acc:.1f}%  (high only because most hours are dry; "
        f"judge rain with precision/recall, not accuracy)")


# ----------------------------------- RUN ------------------------------------
def run(df: pd.DataFrame):
    os.makedirs(OUT, exist_ok=True)
    d = df.copy()
    d.index = d.index.tz_convert(TZ)                   # local time for hour/month patterns
    overview(d); target_stats(d); plot_distributions(d); plot_timeseries(d)
    plot_cycles(d); aqi_section(d); rain_section(d); wind_section(d)
    correlations(d); memory_and_baseline(d)
    with open(f"{OUT}/summary.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(LINES))
    log(f"\nDone. Figures and summary.txt are in ./{OUT}/")


if __name__ == "__main__":
    pd.set_option("display.width", 200, "display.max_columns", None)
    run(load_clean())