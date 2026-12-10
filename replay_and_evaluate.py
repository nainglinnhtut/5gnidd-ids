#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Replay CSV rows into the running FastAPI model endpoint and evaluate metrics.

Examples
--------
python replay_and_evaluate.py \
  --files "Encoded.csv" \
  --model LogReg \
  --limit 50000 \
  --delay 0.0 \
  --label-col "Label" \
  --label-pos "Malicious" \
  --out results/encoded_replay_logreg_50k.csv

Notes
-----
- Converts NaN/inf to JSON-null for requests.
- Keeps original values for metric computation.
- Infers y_true from --label-col/--label-pos. If not provided,
  falls back to filename inference (contains 'benign' -> 0 else 1).
- Saves:
  * <out>.csv : per-row results (file,row_idx,status,error,latency_ms,label,proba,y_true)
  * <stem>.thresholds.csv : metrics across thresholds
  * <stem>.pr.csv / <stem>.roc.csv : curve points
  * <stem>.summary.json : summary including latency stats
"""

import argparse, json, math, time
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np
import pandas as pd
import requests
from sklearn.metrics import (
    precision_recall_curve, roc_curve, roc_auc_score, average_precision_score,
    precision_score, recall_score, f1_score, accuracy_score, confusion_matrix
)

def _mkdirp(p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)

def fetch_schema(base_url: str) -> List[str]:
    """Fetch raw schema from API and return feature-name list."""
    url = f"{base_url.rstrip('/')}/schema/raw"
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    sch = r.json()
    # API might return list[str] or list[{"name":..., "type":...}]
    if isinstance(sch, list):
        if sch and isinstance(sch[0], dict):
            return [f["name"] for f in sch if isinstance(f, dict) and "name" in f]
        return list(sch)

    if isinstance(sch, dict):
        for key in ("features", "raw", "columns", "schema"):
            if key in sch:
                payload = sch[key]
                if isinstance(payload, list):
                    if payload and isinstance(payload[0], dict):
                        return [f["name"] for f in payload if isinstance(f, dict) and "name" in f]
                    return list(payload)
        # Some APIs wrap one level deeper, try to find a list inside
        for v in sch.values():
            if isinstance(v, list):
                if v and isinstance(v[0], dict) and "name" in v[0]:
                    return [f["name"] for f in v if isinstance(f, dict) and "name" in f]
                return list(v)

    raise ValueError(f"Unexpected schema payload: {type(sch)} -> {sch}")

def to_jsonable(v: Any) -> Any:
    """Convert value to JSON-compatible (NaN/inf -> None)."""
    try:
        if v is None:
            return None
        if isinstance(v, float):
            if math.isnan(v) or math.isinf(v):
                return None
            return v
        if pd.isna(v):
            return None
        if isinstance(v, (np.floating, np.integer)):
            vv = v.item()
            if isinstance(vv, float) and (math.isnan(vv) or math.isinf(vv)):
                return None
            return vv
        return v
    except Exception:
        return None

def infer_label_from_filename(path: str) -> int:
    """Heuristic: 'benign' in filename => 0 else 1."""
    name = Path(path).name.lower()
    return 0 if "benign" in name else 1

def load_csv_rows(file_path: str, limit: Optional[int]) -> pd.DataFrame:
    """Load up to limit rows from CSV (robust to mixed dtypes)."""
    df = pd.read_csv(file_path, low_memory=False)
    if limit is not None:
        df = df.head(limit)
    return df

def compute_metrics_frame(y_true: np.ndarray, proba: np.ndarray) -> pd.DataFrame:
    """Return a DataFrame of threshold -> metrics."""
    rows = []
    thr_list = np.unique(np.concatenate(([0.0], proba, [1.0])))
    for t in thr_list:
        y_pred = (proba >= t).astype(int)
        P = precision_score(y_true, y_pred, zero_division=0)
        R = recall_score(y_true, y_pred, zero_division=0)
        F1 = f1_score(y_true, y_pred, zero_division=0)
        ACC = accuracy_score(y_true, y_pred)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
        rows.append({
            "threshold": float(t),
            "precision": float(P),
            "recall": float(R),
            "f1": float(F1),
            "accuracy": float(ACC),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)
        })
    return pd.DataFrame(rows).sort_values("threshold").reset_index(drop=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", required=True, help="One or more CSV files to replay")
    ap.add_argument("--model", required=True, help="Model name as exposed by API (/models)")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000", help="API base URL")
    ap.add_argument("--limit", type=int, default=None, help="Max rows per file")
    ap.add_argument("--delay", type=float, default=0.0, help="Sleep seconds between requests")
    ap.add_argument("--timeout", type=float, default=60.0, help="Request timeout seconds")
    ap.add_argument("--out", default="results/replay.csv", help="Per-row output CSV path")
    ap.add_argument("--dry-run", action="store_true", help="Don't call API; just print first payloads")
    ap.add_argument("--label-col", default=None, help="Column holding ground truth label")
    ap.add_argument("--label-pos", default="Malicious", help="String value in label-col indicating positive class")
    args = ap.parse_args()

    base_url = args.base_url.rstrip("/")
    out_csv = Path(args.out)
    _mkdirp(out_csv)

    # 1) Get schema / feature names
    try:
        feat_names = fetch_schema(base_url)
    except Exception as e:
        print(f"[ERROR] Failed to fetch schema from {base_url}/schema/raw: {e}")
        return

    print(f"[INFO] Schema expects {len(feat_names)} fields.")

    rows_out = []

    for file_path in args.files:
        df = load_csv_rows(file_path, args.limit)
        print(f"[INFO] Loaded {len(df)} rows from {file_path}.")

        # Establish ground truth vector if possible
        if args.label_col and args.label_col in df.columns:
            pos_norm = str(args.label_pos).strip().lower()
            lbls = df[args.label_col].astype(str).str.strip().str.lower()
            y_true_list = [1 if v == pos_norm else 0 for v in lbls]
        else:
            inferred = infer_label_from_filename(file_path)
            y_true_list = [inferred] * len(df)

        # 2) Iterate rows and call API
        for i, row in df.iterrows():
            features: Dict[str, Any] = {}
            for name in feat_names:
                val = row[name] if name in row.index else None
                features[name] = to_jsonable(val)

            payload = {"model_name": args.model, "features": features}

            if args.dry_run and i < 3:
                js = json.dumps(payload)
                print(js[:300] + ("..." if len(js) > 300 else ""))

            t0 = time.perf_counter()
            status = None
            err = None
            yhat = None
            proba = None
            try:
                if not args.dry_run:
                    r = requests.post(f"{base_url}/predict", json=payload, timeout=args.timeout)
                    status = r.status_code
                    if r.status_code == 200:
                        js = r.json()
                        yhat = js.get("label", None)
                        proba = js.get("proba", None)
                    else:
                        try:
                            err = r.json()
                        except Exception:
                            err = r.text
                else:
                    status = 204  # no content in dry-run
            except Exception as e:
                status = 0
                err = str(e)

            latency_ms = (time.perf_counter() - t0) * 1000.0

            rows_out.append({
                "file": str(file_path),
                "row_idx": int(i),
                "status": int(status) if status is not None else None,
                "error": err,
                "latency_ms": float(latency_ms),
                "label": int(yhat) if yhat is not None else None,
                "proba": float(proba) if proba is not None else None,
                "y_true": int(y_true_list[i]) if y_true_list[i] is not None else None
            })

            if args.delay:
                time.sleep(args.delay)

    # 3) Save per-row results
    res_df = pd.DataFrame(rows_out)
    _mkdirp(out_csv)
    res_df.to_csv(out_csv, index=False)
    print(f"[SAVED] Per-row results -> {out_csv} ({len(res_df)} rows)")

    # 4) Compute metrics (only for successful rows with both proba and y_true)
    ok = res_df.dropna(subset=["proba", "y_true"]).copy()
    if ok.empty:
        print("[WARN] No successful rows with proba & y_true. Skipping metrics.")
        return

    y_true = ok["y_true"].astype(int).to_numpy()
    proba = ok["proba"].astype(float).to_numpy()

    thr_df = compute_metrics_frame(y_true, proba)
    stem = out_csv.with_suffix("")  # remove .csv
    thr_path = Path(f"{stem}.thresholds.csv")
    thr_df.to_csv(thr_path, index=False)

    best_idx = int(thr_df["f1"].idxmax())
    best_row = thr_df.loc[best_idx].to_dict()

    # PR/ROC (if both classes present)
    pr_path = Path(f"{stem}.pr.csv")
    roc_path = Path(f"{stem}.roc.csv")
    pr_auc = None
    roc_auc = None
    try:
        precision, recall, _ = precision_recall_curve(y_true, proba)
        pd.DataFrame({"precision": precision, "recall": recall}).to_csv(pr_path, index=False)
        pr_auc = float(average_precision_score(y_true, proba))
    except Exception as e:
        print(f"[WARN] PR computation failed: {e}")

    try:
        fpr, tpr, _ = roc_curve(y_true, proba)
        pd.DataFrame({"fpr": fpr, "tpr": tpr}).to_csv(roc_path, index=False)
        roc_auc = float(roc_auc_score(y_true, proba))
    except Exception as e:
        print(f"[WARN] ROC computation failed: {e}")

    lat_ok = ok["latency_ms"].astype(float)
    lat_summary = {
        "count": int(lat_ok.shape[0]),
        "mean_ms": float(lat_ok.mean()),
        "p50_ms": float(np.percentile(lat_ok, 50)),
        "p95_ms": float(np.percentile(lat_ok, 95)),
        "p99_ms": float(np.percentile(lat_ok, 99)),
    }

    summary = {
        "input_files": [str(p) for p in args.files],
        "model": args.model,
        "rows_sent": int(res_df.shape[0]),
        "rows_scored": int(ok.shape[0]),
        "class_balance": {
            "positives": int((y_true == 1).sum()),
            "negatives": int((y_true == 0).sum()),
        },
        "best_threshold": best_row,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "latency": lat_summary,
        "artifacts": {
            "per_row_csv": str(out_csv),
            "thresholds_csv": str(thr_path),
            "pr_csv": str(pr_path),
            "roc_csv": str(roc_path),
        }
    }
    summ_path = Path(f"{stem}.summary.json")
    with open(summ_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("[SUMMARY]")
    print(json.dumps(summary, indent=2))
    print(f"[SAVED] thresholds -> {thr_path}")
    print(f"[SAVED] PR -> {pr_path}")
    print(f"[SAVED] ROC -> {roc_path}")
    print(f"[SAVED] summary -> {summ_path}")

if __name__ == "__main__":
    main()
