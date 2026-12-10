# monitor_aggregate.py
import argparse, os, math, pandas as pd
from datetime import datetime

def safe_num(x):
    try:
        return float(x)
    except Exception:
        return math.nan

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True,
                    help="Per-row result CSV from replay_and_evaluate.py (e.g., results/mixed_eval_xxx.csv)")
    ap.add_argument("--batch-size", type=int, default=1000,
                    help="Rows per batch window (default: 1000)")
    ap.add_argument("--out", default="results/monitor_log.csv",
                    help="Output CSV to append/overwrite")
    ap.add_argument("--mode", choices=["append","overwrite"], default="overwrite",
                    help="Write mode (default: overwrite)")
    args = ap.parse_args()

    df = pd.read_csv(args.inp)
    # expected columns: file, row_idx, status, error, latency_ms, label_true (or label), proba
    # your script sometimes stores ground truth as `label` not `label_true`
    if "label_true" in df.columns:
        y_col = "label_true"
    elif "label" in df.columns:
        y_col = "label"
    else:
        y_col = None

    # Clean numeric columns
    if "proba" in df.columns:
        df["proba"] = df["proba"].map(safe_num)
    if "latency_ms" in df.columns:
        df["latency_ms"] = df["latency_ms"].map(safe_num)

    # Create batch id
    bs = args.batch_size
    df = df.sort_values(by=["file","row_idx"] if "row_idx" in df.columns else df.index)
    df["batch_id"] = (df.reset_index().index // bs).astype(int)

    rows = []
    now = datetime.utcnow().isoformat()

    for b, g in df.groupby("batch_id"):
        n = len(g)
        # Prediction-side counts
        n_pred_attack = int((g["proba"] >= 0.5).sum()) if "proba" in g else None
        mean_proba = float(g["proba"].mean()) if "proba" in g else None
        p50_proba  = float(g["proba"].quantile(0.5)) if "proba" in g else None
        p95_proba  = float(g["proba"].quantile(0.95)) if "proba" in g else None
        max_proba  = float(g["proba"].max()) if "proba" in g else None

        # Latency
        mean_lat   = float(g["latency_ms"].mean()) if "latency_ms" in g else None
        p50_lat    = float(g["latency_ms"].quantile(0.5)) if "latency_ms" in g else None
        p95_lat    = float(g["latency_ms"].quantile(0.95)) if "latency_ms" in g else None
        p99_lat    = float(g["latency_ms"].quantile(0.99)) if "latency_ms" in g else None

        # Ground truth counts (if available)
        n_pos = int(g[y_col].sum()) if (y_col and g[y_col].notna().all() and g[y_col].isin([0,1]).all()) else None
        n_neg = (n - n_pos) if n_pos is not None else None

        rows.append({
            "ts_utc": now,
            "source_file": ";".join(sorted(map(str, g["file"].unique()))) if "file" in g else "",
            "batch_id": int(b),
            "rows": int(n),
            "mean_proba": mean_proba,
            "p50_proba": p50_proba,
            "p95_proba": p95_proba,
            "max_proba": max_proba,
            "pred_attack@0.5": n_pred_attack,
            "lat_mean_ms": mean_lat,
            "lat_p50_ms": p50_lat,
            "lat_p95_ms": p95_lat,
            "lat_p99_ms": p99_lat,
            "gt_pos": n_pos,
            "gt_neg": n_neg,
        })

    out_df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    if args.mode == "append" and os.path.exists(args.out):
        prev = pd.read_csv(args.out)
        out_df = pd.concat([prev, out_df], ignore_index=True)
    out_df.to_csv(args.out, index=False)
    print(f"[MONITOR] wrote {len(out_df)} rows -> {args.out}")

if __name__ == "__main__":
    main()
