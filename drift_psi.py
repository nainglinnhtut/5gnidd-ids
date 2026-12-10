"""Drift check between two replay runs.

Compares the model's predicted-probability distributions from two outputs of
replay_and_evaluate.py using the Population Stability Index (PSI) and a
two-sample Kolmogorov-Smirnov test. If labels are present, it also reports the
attack rate and F1 of each run, so a shift in traffic mix can be told apart
from a drop in detection quality.

Example:
    python drift_psi.py --a results/sliceA.csv --b results/sliceB.csv
"""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import f1_score

LABEL_CANDIDATES = ["label_true", "y_true", "truth"]


def psi(ref, comp, nbins=10):
    """Population Stability Index with quantile bins taken from the reference sample.

    Same formula as used in the dissertation (05_Replay_and_Drift_Analysis.ipynb), so the
    reported PSI can be reproduced. Note: when the reference probabilities are concentrated
    near 0 and 1, several quantile edges coincide, which makes PSI very sensitive to the
    class mix of the two samples.
    """
    ref = np.asarray(ref, dtype=float)
    comp = np.asarray(comp, dtype=float)
    bins = np.quantile(ref, np.linspace(0, 1, nbins + 1))
    bins[0], bins[-1] = -np.inf, np.inf
    r = np.histogram(ref, bins=bins)[0] / len(ref)
    c = np.histogram(comp, bins=bins)[0] / len(comp)
    r = np.clip(r, 1e-6, None)
    c = np.clip(c, 1e-6, None)
    return float(np.sum((r - c) * np.log(r / c)))


def load(path):
    df = pd.read_csv(path, low_memory=False)
    if "status" in df.columns:
        df = df[df["status"] == 200].copy()
    df["proba"] = pd.to_numeric(df["proba"], errors="coerce")
    df = df.dropna(subset=["proba"])
    y = None
    for col in LABEL_CANDIDATES:
        if col in df.columns:
            y = pd.to_numeric(df[col], errors="coerce")
            break
    return df["proba"].to_numpy(), (None if y is None else y.to_numpy())


def describe(proba, y, threshold):
    out = {"rows": int(len(proba)), "mean_proba": float(np.mean(proba))}
    if y is not None:
        mask = ~np.isnan(y)
        yt = y[mask].astype(int)
        yp = (proba[mask] >= threshold).astype(int)
        out["attack_rate"] = float(yt.mean())
        out["f1"] = float(f1_score(yt, yp, zero_division=0))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="Reference replay CSV (needs a 'proba' column)")
    ap.add_argument("--b", required=True, help="Comparison replay CSV")
    ap.add_argument("--bins", type=int, default=10)
    ap.add_argument("--threshold", type=float, default=0.5, help="Decision threshold for F1")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    pa, ya = load(args.a)
    pb, yb = load(args.b)
    ks = ks_2samp(pa, pb)
    result = {
        "psi_proba": psi(pa, pb, args.bins),
        "ks_stat": float(ks.statistic),
        "ks_pvalue": float(ks.pvalue),
        "a": describe(pa, ya, args.threshold),
        "b": describe(pb, yb, args.threshold),
    }
    level = "none" if result["psi_proba"] < 0.1 else "moderate" if result["psi_proba"] < 0.25 else "major"
    result["psi_level"] = level

    print(json.dumps(result, indent=2))
    if "f1" in result["a"] and "f1" in result["b"]:
        df1 = result["b"]["f1"] - result["a"]["f1"]
        dmix = result["b"]["attack_rate"] - result["a"]["attack_rate"]
        print(f"\nPSI level: {level}. Attack-rate change: {dmix:+.3f}. F1 change: {df1:+.3f}.")
        if level != "none" and abs(df1) < 0.01:
            print("Output distribution shifted but F1 held: likely a change in traffic mix, not model failure.")

    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
