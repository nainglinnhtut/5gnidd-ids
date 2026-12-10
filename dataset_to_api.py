# dataset_to_api.py
# Stream rows from dataset CSV files to your running FastAPI IDS (/predict).

import argparse
import time
import json
import requests
import pandas as pd

API_BASE = "http://127.0.0.1:8000"
PRED_URL = f"{API_BASE}/predict"
SCHEMA_URL = f"{API_BASE}/schema/raw"

def fetch_schema():
    """Return list of (name, type) from /schema/raw; robust to different shapes."""
    r = requests.get(SCHEMA_URL, timeout=10)
    r.raise_for_status()
    sch = r.json()

    # Case A: list of strings  -> ["Seq","Dur",...]
    if isinstance(sch, list) and all(isinstance(x, str) for x in sch):
        return [(name, "number") for name in sch]  # assume numeric unless text seen

    # Case B: list of dicts    -> [{"name":"Seq","type":"number"}, ...]
    if isinstance(sch, list) and all(isinstance(x, dict) for x in sch):
        out = []
        for f in sch:
            name = f.get("name")
            ftype = f.get("type", "number")
            if name:
                out.append((name, ftype))
        return out

    # Case C: dict with 'features'
    if isinstance(sch, dict) and "features" in sch:
        feats = sch["features"]
        if isinstance(feats, dict):
            return [(k, feats[k].get("type", "number")) for k in feats]
        if isinstance(feats, list):
            if all(isinstance(x, str) for x in feats):
                return [(name, "number") for name in feats]
            if all(isinstance(x, dict) for x in feats):
                return [(f.get("name"), f.get("type", "number")) for f in feats if f.get("name")]

    # Fallback: try to coerce anything to names
    if isinstance(sch, dict):
        return [(k, "number") for k in sch.keys()]

    raise ValueError(f"Unrecognized schema format from {SCHEMA_URL}: {type(sch)}")

def load_csv(path, limit=None):
    df = pd.read_csv(path, low_memory=False)
    if limit:
        df = df.head(limit)
    return df

def build_features(row, schema):
    """
    Return a dict with exactly the fields the API expects.
    Missing numeric -> 0, missing text -> "".
    """
    feat = {}
    for name, ftype in schema:
        if name in row:
            val = row[name]
        else:
            # default per type
            val = "" if (isinstance(ftype, str) and ftype.lower().startswith("str")) else 0

        # pandas -> python, and fill NaN
        if pd.isna(val):
            val = "" if (isinstance(ftype, str) and ftype.lower().startswith("str")) else 0
        if hasattr(val, "item"):
            val = val.item()

        feat[name] = val
    return feat

def stream(csv_path, model, delay, limit=None, dry_run=False):
    schema = fetch_schema()
    df = load_csv(csv_path, limit)

    print(f"[INFO] Schema expects {len(schema)} fields.")
    print(f"[INFO] Loaded {len(df)} rows from {csv_path}.")
    print(f"[INFO] Model={model}  Delay={delay}s  Dry-run={dry_run}\n")

    ok, err = 0, 0
    for i, row in df.iterrows():
        feats = build_features(row, schema)

        if dry_run:
            if i < 3:
                preview = {"model_name": model, "features": feats}
                print(json.dumps(preview, ensure_ascii=False)[:220] + " ...")
            ok += 1
            time.sleep(delay)
            continue

        payload = {"model_name": model, "features": feats}
        try:
            r = requests.post(PRED_URL, json=payload, timeout=30)
            r.raise_for_status()
            out = r.json()
            print(f"[{i}] label={out.get('label')} proba={out.get('proba')}")
            ok += 1
        except Exception as e:
            print(f"[{i}] ERROR -> {e}")
            err += 1

        time.sleep(delay)

    print(f"\n[DONE] Sent={ok}  Errors={err}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True, help="Path to CSV (e.g. BS1_each_attack_csv/UDPFlood1.csv)")
    ap.add_argument("--model", default="LogReg", help="Model name from /models")
    ap.add_argument("--delay", type=float, default=0.05, help="Seconds between rows")
    ap.add_argument("--limit", type=int, default=None, help="Only send first N rows")
    ap.add_argument("--dry-run", action="store_true", help="Don’t call API; just show first payloads")
    args = ap.parse_args()
    stream(args.file, args.model, args.delay, args.limit, args.dry_run)
