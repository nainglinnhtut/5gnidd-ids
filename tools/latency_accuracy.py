import argparse, pandas as pd, numpy as np, matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score

def metrics_from_csv(path, thr):
    df = pd.read_csv(path)
    if "status" in df.columns: df = df[df["status"]==200]
    y = (df["label_true"] if "label_true" in df.columns else df["label"]).astype(int)
    p = df["proba"].astype(float)
    yhat = (p>=thr).astype(int)
    acc = accuracy_score(y, yhat)
    lat = df["latency_ms"].astype(float).median() if "latency_ms" in df.columns else np.nan
    return acc, lat, len(df)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out-png", default="results/latency_accuracy.png")
    args = ap.parse_args()
    assert len(args.results)==len(args.names)

    pts=[]
    for path,name in zip(args.results,args.names):
        acc, lat, n = metrics_from_csv(path, args.threshold)
        pts.append((name, acc, lat, n))
        print(f"{name:15s}  acc@{args.threshold:.2f}={acc:.4f}  median_latency_ms={lat:.2f}  n={n}")

    plt.figure(figsize=(7,4))
    for name,acc,lat,n in pts:
        plt.scatter(lat, acc)
        plt.text(lat, acc, name)
    plt.xlabel("Median latency (ms)")
    plt.ylabel(f"Accuracy @thr={args.threshold:.2f}")
    plt.title("Latency vs Accuracy")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(args.out_png, dpi=160)
    print(f"[SAVED] {args.out_png}")

if __name__ == "__main__":
    main()
