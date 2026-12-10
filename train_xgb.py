import argparse, json, os, warnings
import numpy as np
import pandas as pd
import joblib
import requests
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score, precision_recall_curve
)
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

API_SCHEMA_URL = "http://127.0.0.1:8000/schema/raw"
CATS = ["Attack Type", "Attack Tool"]  # categorical in your schema
TARGET = "Label"                        # in Encoded.csv
POSITIVE = "Malicious"                  # map to 1

def fetch_schema_features():
    r = requests.get(API_SCHEMA_URL, timeout=10)
    r.raise_for_status()
    data = r.json()
    # API returns: {"count": ..., "features": [...], "categorical_choices": {...}}
    feats = data["features"]
    return feats

def load_data(path, features):
    df = pd.read_csv(path)
    # Map label -> 0/1
    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' not found in {path}")
    y = (df[TARGET].astype(str).str.strip().str.lower() == POSITIVE.lower()).astype(int)

    # Keep only schema features (95) and ensure order matches API
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise ValueError(f"Missing features in data: {missing[:10]} ... ({len(missing)} total)")

    X = df[features].copy()

    # Clean weird values
    for col in X.columns:
        if X[col].dtype.kind in "fc":
            X[col].replace([np.inf, -np.inf], np.nan, inplace=True)

    return X, y

def build_pipeline(features):
    # numeric = all schema features except the two categoricals present in API
    numeric = [f for f in features if f not in CATS]
    categorical = [f for f in CATS if f in features]

    pre = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    # XGB with sane defaults; tuned for tabular & class imbalance
    xgb = XGBClassifier(
        n_estimators=600,
        learning_rate=0.05,
        max_depth=8,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        tree_method="hist",
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=0,  # use all
    )

    pipe = Pipeline(steps=[("pre", pre), ("clf", xgb)])
    meta = {
        "schema_features": features,
        "categoricals": categorical,
        "numeric": [f for f in features if f not in categorical],
        "target": TARGET,
        "positive_label": POSITIVE,
    }
    return pipe, meta

def fit_with_early_stopping(pipe, X_train, y_train, X_val, y_val):
    # We need access to the inner XGB to pass eval_set — use set_params
    clf: XGBClassifier = pipe.named_steps["clf"]
    pre = pipe.named_steps["pre"]
    # Fit the preprocessor first to transform dev/val
    X_train_t = pre.fit_transform(X_train)
    X_val_t   = pre.transform(X_val)

    # Compute scale_pos_weight to help with imbalance
    pos = float((y_train == 1).sum())
    neg = float((y_train == 0).sum())
    spw = max(1.0, neg / (pos + 1e-9))
    clf.set_params(scale_pos_weight=spw)

    clf.set_params(early_stopping_rounds=50)
    
    clf.fit(
        X_train_t, y_train,
        eval_set=[(X_val_t, y_val)],
        verbose=False,
    )

    # Reattach the fitted preprocessor and classifier
    pipe.named_steps["pre"] = pre
    pipe.named_steps["clf"] = clf
    return pipe

def find_best_threshold(y_true, proba):
    ps, rs, ts = precision_recall_curve(y_true, proba)
    best_f1 = -1.0
    best_t = 0.5
    for p, r, t in zip(ps[:-1], rs[:-1], ts):
        f1 = 0.0 if (p + r) == 0 else 2 * p * r / (p + r)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t, best_f1

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="Encoded/Encoded.csv")
    ap.add_argument("--out", default="artifacts2/ml/XGB_new.joblib")
    ap.add_argument("--val-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    Path(os.path.dirname(args.out)).mkdir(parents=True, exist_ok=True)

    print("[INFO] Fetching API schema…")
    schema_features = fetch_schema_features()

    print(f"[INFO] Loading data: {args.data}")
    X, y = load_data(args.data, schema_features)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=args.val_size, random_state=args.seed, stratify=y
    )

    print("[INFO] Building pipeline…")
    pipe, meta = build_pipeline(schema_features)

    print("[INFO] Training XGBoost (with early stopping)…")
    pipe = fit_with_early_stopping(pipe, X_train, y_train, X_val, y_val)

    print("[INFO] Evaluating on validation set…")
    proba_val = pipe.predict_proba(X_val)[:, 1]
    roc = roc_auc_score(y_val, proba_val)
    pr  = average_precision_score(y_val, proba_val)
    t_best, f1_best = find_best_threshold(y_val, proba_val)

    summary = {
        "roc_auc_val": float(roc),
        "pr_auc_val": float(pr),
        "best_threshold_val": float(t_best),
        "best_f1_val": float(f1_best),
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "class_balance_train": {
            "pos": int((y_train==1).sum()), "neg": int((y_train==0).sum())
        },
        "class_balance_val": {
            "pos": int((y_val==1).sum()), "neg": int((y_val==0).sum())
        },
        "meta": meta,
    }

    print(json.dumps(summary, indent=2))

    # Save model
    joblib.dump(pipe, args.out)
    # Save threshold beside it
    thr_path = args.out + ".threshold.json"
    with open(thr_path, "w") as f:
        json.dump({"best_threshold_val": t_best}, f, indent=2)

    print(f"[SAVED] Model -> {args.out}")
    print(f"[SAVED] Threshold -> {thr_path}")

if __name__ == "__main__":
    main()