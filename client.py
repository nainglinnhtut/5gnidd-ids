# client.py
import argparse, json, sys
from pathlib import Path
import requests

def load_schema(base_url):
    r = requests.get(f"{base_url.rstrip('/')}/schema/raw", timeout=15)
    r.raise_for_status()
    s = r.json()
    # Expecting: {"features": [...], "numeric": [...], "categorical": [...]}
    if not isinstance(s, dict) or not isinstance(s.get("features"), list):
        raise RuntimeError("Unexpected /schema/raw format.")
    return s

def load_models(base_url):
    r = requests.get(f"{base_url.rstrip('/')}/models", timeout=15)
    r.raise_for_status()
    return r.json().get("models", [])

def normalize_sample(sample_obj):
    """
    Accepts either:
      {"model_name":"LogReg","features":{...}}   <-- preferred
      {"model_name":"LogReg","data":{...}}       <-- old shape
      {"features":{...}} or {"data":{...}}       <-- model via CLI
    Returns (maybe_model_name, features_dict)
    """
    if not isinstance(sample_obj, dict):
        raise ValueError("Sample must be a JSON object.")
    model_name = sample_obj.get("model_name")
    feats = sample_obj.get("features")
    if feats is None:
        feats = sample_obj.get("data")
    if feats is None or not isinstance(feats, dict):
        raise ValueError("Sample must include a 'features' (or legacy 'data') object.")
    return model_name, feats

def make_default_payload(schema, prefer_benign=True):
    features = schema["features"]
    numeric = set(schema.get("numeric", []))
    categorical = set(schema.get("categorical", []))
    payload = {}
    for f in features:
        if f in numeric:
            payload[f] = 0
        elif f in categorical:
            # sensible defaults for your dataset
            if prefer_benign and "Attack" in f:
                payload[f] = "Benign"
            else:
                payload[f] = "Benign"  # generic default; adjust if needed
        else:
            # unknown type: default to 0
            payload[f] = 0
    return payload

def reconcile_features(schema, provided):
    """Keep only known features and fill any missing with defaults."""
    features = schema["features"]
    numeric = set(schema.get("numeric", []))
    categorical = set(schema.get("categorical", []))

    # Start with defaults, then overwrite with provided values for known keys
    merged = make_default_payload(schema)
    for k, v in provided.items():
        if k in features:
            merged[k] = v  # trust caller

    # Done: merged now has exactly the required keys in any order
    return merged

def main():
    ap = argparse.ArgumentParser(description="Tiny client for 5GNIDD FastAPI")
    ap.add_argument("--url", default="http://127.0.0.1:8000", help="Base URL of the API")
    ap.add_argument("--model", required=False, help="Model name to use (e.g., LogReg)")
    ap.add_argument("--sample", type=str, help="Path to JSON sample file")
    ap.add_argument("--print-features", action="store_true", help="Print feature list and exit")
    args = ap.parse_args()

    base_url = args.url.rstrip("/")
    schema = load_schema(base_url)
    models = load_models(base_url)

    if args.print_features:
        print(f"{len(schema['features'])} features:")
        for f in schema["features"]:
            print(f)
        return

    model_name = args.model
    features_payload = None

    if args.sample:
        # Load user's sample and normalize field names
        sample_path = Path(args.sample)
        with sample_path.open("r", encoding="utf-8") as f:
            sample_obj = json.load(f)
        sample_model, sample_feats = normalize_sample(sample_obj)
        if model_name is None and sample_model:
            model_name = sample_model
        features_payload = reconcile_features(schema, sample_feats)
    else:
        # Build a default “Benign-ish” payload with zeros + 'Benign' cats
        features_payload = make_default_payload(schema)

    if not model_name:
        # Pick first available if not specified
        if not models:
            print("No models exposed by the API. Is the server running?", file=sys.stderr)
            sys.exit(2)
        model_name = models[0]

    if model_name not in models:
        print(f"Model '{model_name}' not found. Available: {models}", file=sys.stderr)
        sys.exit(2)

    body = {
        "model_name": model_name,
        "features": features_payload
    }

    r = requests.post(f"{base_url}/predict", json=body, timeout=60)
    try:
        r.raise_for_status()
    except Exception:
        print("HTTP error:", r.status_code, r.text, file=sys.stderr)
        sys.exit(2)

    resp = r.json()
    print(json.dumps(resp, indent=2))

if __name__ == "__main__":
    main()
