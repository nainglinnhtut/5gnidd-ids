# streamlit_app.py
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# ----------------------------
# Page & Style
# ----------------------------
st.set_page_config(
    page_title="5GNIDD – Lightweight Monitoring",
    layout="wide",
)

st.title("5GNIDD – Lightweight Monitoring")

# ----------------------------
# Sidebar: file + refresh
# ----------------------------
with st.sidebar:
    st.header("Select monitor log")

    default_path = "results/monitor_log.csv"
    log_path = st.text_input("Path to CSV", value=default_path)

    st.markdown("---")
    auto = st.checkbox("Auto-refresh", value=False)
    refresh_sec = st.number_input("Refresh every (sec)", 5, 300, 60, help="Effective only if Auto-refresh is on")

# ----------------------------
# Data loading helpers
# ----------------------------
@st.cache_data(show_spinner=False)
def load_monitor_csv(path_str: str) -> pd.DataFrame:
    p = Path(path_str)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p.resolve()}")
    df = pd.read_csv(p)

    # Normalize expected columns & types
    # Required columns produced by monitor_aggregate.py
    expected = [
        "ts_utc", "source_file", "batch_id",
        "rows", "mean_proba", "p50_proba", "p95_proba", "max_proba",
        "pred_attack@0.5",
        "lat_mean_ms", "lat_p50_ms", "lat_p95_ms", "lat_p99_ms",
        "gt_pos", "gt_neg",
    ]
    for col in expected:
        if col not in df.columns:
            # Create missing columns with 0’s to be robust
            df[col] = 0

    # Coerce numerics
    num_cols = [
        "batch_id", "rows", "mean_proba", "p50_proba", "p95_proba", "max_proba",
        "pred_attack@0.5",
        "lat_mean_ms", "lat_p50_ms", "lat_p95_ms", "lat_p99_ms",
        "gt_pos", "gt_neg",
    ]
    df[num_cols] = df[num_cols].apply(pd.to_numeric, errors="coerce").fillna(0)

    # Sort by batch_id if present
    if "batch_id" in df.columns:
        df = df.sort_values("batch_id").reset_index(drop=True)

    return df


def safe_ratio(num, den):
    return float(num) / float(den) if float(den) > 0 else 0.0


# ----------------------------
# Load data
# ----------------------------
err_box = st.empty()
try:
    df = load_monitor_csv(log_path)
except Exception as e:
    err_box.error(f"⚠️ {e}")
    st.stop()

# ----------------------------
# Top KPIs
# ----------------------------
total_batches = int(df.shape[0])
total_rows = int(df["rows"].sum())

# Weighted mean probability across all samples
weighted_mean_proba = safe_ratio((df["mean_proba"] * df["rows"]).sum(), total_rows)

# Overall attack rate at threshold 0.5
overall_attack_rate = safe_ratio(df["pred_attack@0.5"].sum(), total_rows)

# Overall latency p95 (rows-weighted)
weighted_lat_p95 = safe_ratio((df["lat_p95_ms"] * df["rows"]).sum(), total_rows)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Batches", f"{total_batches}")
col2.metric("Samples (sum)", f"{total_rows:,}")
col3.metric("Mean proba (overall)", f"{weighted_mean_proba:.3f}")
col4.metric("Attack rate @0.5 (overall)", f"{overall_attack_rate*100:.2f}%")

# ----------------------------
# Alert banners (simple policy)
# ----------------------------
# Tune these to your environment
ATTACK_WARN = 0.10
ATTACK_ALERT = 0.30
PROBA_ALERT = 0.80     # high global mean probability
LAT_P95_WARN = 80.0    # ms
LAT_P95_ALERT = 120.0  # ms

if overall_attack_rate >= ATTACK_ALERT:
    st.error(f"🚨 **High attack rate**: {overall_attack_rate*100:.2f}% (threshold {ATTACK_ALERT*100:.0f}%)")
elif overall_attack_rate >= ATTACK_WARN:
    st.warning(f"⚠️ **Elevated attack rate**: {overall_attack_rate*100:.2f}%")

if weighted_mean_proba >= PROBA_ALERT:
    st.warning(f"⚠️ **Elevated mean probability**: {weighted_mean_proba:.3f} (≥ {PROBA_ALERT:.2f})")

if weighted_lat_p95 >= LAT_P95_ALERT:
    st.error(f"🚨 **High latency (p95)**: {weighted_lat_p95:.1f} ms (>{LAT_P95_ALERT:.0f} ms)")
elif weighted_lat_p95 >= LAT_P95_WARN:
    st.warning(f"⚠️ **Latency (p95)**: {weighted_lat_p95:.1f} ms")

# ----------------------------
# Trends
# ----------------------------
st.subheader("Trends")

left, right = st.columns(2)

with left:
    st.caption("Mean probability by batch")
    prob_plot = df[["batch_id", "mean_proba"]].set_index("batch_id")
    st.line_chart(prob_plot)

with right:
    st.caption("Attack rate @0.5 by batch")
    # Derive batch-wise attack rate if rows > 0
    rate_df = df.copy()
    rate_df["attack_rate"] = rate_df.apply(
        lambda r: safe_ratio(r["pred_attack@0.5"], r["rows"]), axis=1
    )
    rate_plot = rate_df[["batch_id", "attack_rate"]].set_index("batch_id")
    st.line_chart(rate_plot)

st.subheader("Latency")
lat_plot = df[["batch_id", "lat_mean_ms", "lat_p50_ms", "lat_p95_ms", "lat_p99_ms"]].set_index("batch_id")
st.line_chart(lat_plot)

# ----------------------------
# Recent batches
# ----------------------------
st.subheader("Recent batches (tail)")
# A compact subset of columns that are most useful to glance at
cols_show = [
    "ts_utc", "source_file", "batch_id", "rows",
    "mean_proba", "p50_proba", "p95_proba", "max_proba",
    "pred_attack@0.5",
    "lat_mean_ms", "lat_p50_ms", "lat_p95_ms", "lat_p99_ms",
]
existing_cols = [c for c in cols_show if c in df.columns]
st.dataframe(df[existing_cols].tail(15), use_container_width=True)

# ----------------------------
# Help section
# ----------------------------
with st.expander("How to produce this monitor log"):
    st.markdown(
        """
**Step 1 – Replay and collect per-row results**  
python replay_and_evaluate.py --files "Encoded/benign_test.csv" "BS1_each_attack_csv/BS_each_attack_csv/SYNFlood1.csv" --model XGB_new --limit 5000 --delay 0.0 --label-col Label
--label-pos Malicious --out results/mixed_eval_xgb_new.csv

**Step 2 – Aggregate to batches for monitoring**  
python monitor_aggregate.py --in results/mixed_eval_xgb_new.csv --batch-size 1000 --out results/monitor_log.csv

**Step 3 – Open this app**  
streamlit run streamlit_app.py  
"""
    )
# ----------------------------
# Auto-refresh logic (optional)
# ----------------------------
# This keeps the app simple without extra dependencies.
# The page renders, then sleeps N seconds, then re-runs.
if auto and refresh_sec > 0:
    # show a little hint so it's clear it's enabled
    st.caption(f"🔄 Auto-refreshing every {int(refresh_sec)}s …")
    # Give the browser a moment to render before sleeping
    time.sleep(int(refresh_sec))
    st.experimental_rerun()