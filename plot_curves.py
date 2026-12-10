# plot_curves.py
import argparse, os, pandas as pd
import matplotlib.pyplot as plt

def plot_pr(pr_csv, out_png):
    pr = pd.read_csv(pr_csv)
    plt.figure()
    plt.plot(pr["recall"], pr["precision"], linewidth=2)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision–Recall Curve")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()
    print(f"[PLOT] PR -> {out_png}")

def plot_roc(roc_csv, out_png):
    roc = pd.read_csv(roc_csv)
    plt.figure()
    plt.plot(roc["fpr"], roc["tpr"], linewidth=2)
    plt.plot([0,1],[0,1],'--', linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()
    print(f"[PLOT] ROC -> {out_png}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pr", required=True, help="PR CSV (from replay_and_evaluate)")
    ap.add_argument("--roc", required=True, help="ROC CSV (from replay_and_evaluate)")
    ap.add_argument("--out-prefix", default="results/curves", help="Prefix for PNG outputs")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out_prefix), exist_ok=True)
    plot_pr(args.pr,  args.out_prefix + ".pr.png")
    plot_roc(args.roc, args.out_prefix + ".roc.png")

if __name__ == "__main__":
    main()
