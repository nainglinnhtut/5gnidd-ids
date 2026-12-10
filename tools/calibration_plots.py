import argparse, json, pandas as pd, numpy as np, matplotlib.pyplot as plt
from sklearn.metrics import brier_score_loss
from sklearn.calibration import calibration_curve

def load_cols(path):
    df = pd.read_csv(path)
    if "status" in df.columns: df = df[df["status"]==200]
    y = (df["label_true"] if "label_true" in df.columns else df["label"]).astype(int)
    p = df["proba"].astype(float)
    return y, p

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True, help="CSV files")
    ap.add_argument("--names", nargs="+", required=True, help="Legend names (same length as --results)")
    ap.add_argument("--out-png", default="results/calibration.png")
    ap.add_argument("--bins", type=int, default=10)
    args = ap.parse_args()
    assert len(args.results)==len(args.names)

    plt.figure(figsize=(6,6))
    summary=[]
    for path,name in zip(args.results,args.names):
        y,p = load_cols(path)
        bs = brier_score_loss(y, p)
        prob_true, prob_pred = calibration_curve(y, p, n_bins=args.bins, strategy="uniform")
        plt.plot(prob_pred, prob_true, marker='o', label=f"{name} (Brier={bs:.3f})")
        summary.append({"name":name,"brier":float(bs)})
    plt.plot([0,1],[0,1],"--",label="perfect")
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Fraction of positives")
    plt.title("Reliability (Calibration)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(args.out_png, dpi=160)
    print(f"[SAVED] {args.out_png}")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
