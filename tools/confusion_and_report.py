import argparse, json, pandas as pd
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, average_precision_score

def load_cols(df):
    if "label" in df.columns: y_true = df["label"].astype(int)
    elif "label_true" in df.columns: y_true = df["label_true"].astype(int)
    else: raise SystemExit("❌ label column not found")
    if "proba" not in df.columns: raise SystemExit("❌ proba column not found")
    proba = df["proba"].astype(float)
    return y_true, proba

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="Per-row results CSV (from replay_and_evaluate.py)")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out-json", default=None, help="Save metrics to JSON")
    args = ap.parse_args()

    df = pd.read_csv(args.results)
    df = df[df["status"]==200] if "status" in df.columns else df
    y_true, proba = load_cols(df)
    y_pred = (proba >= args.threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0,1])
    report = classification_report(y_true, y_pred, digits=4, labels=[0,1], target_names=["Benign(0)","Attack(1)"])
    try:
        roc = roc_auc_score(y_true, proba) if len(set(y_true))>1 else float("nan")
    except: roc = float("nan")
    prauc = average_precision_score(y_true, proba)

    print(f"\n=== Confusion @thr={args.threshold:.4f} ===")
    print(cm)
    print("\n=== Classification report ===")
    print(report)
    print(f"ROC AUC: {roc:.4f}   PR AUC: {prauc:.4f}")

    if args.out_json:
        out = {
            "threshold": args.threshold,
            "confusion_matrix": cm.tolist(),
            "roc_auc": None if roc!=roc else roc,
            "pr_auc": prauc,
        }
        with open(args.out_json,"w") as f: json.dump(out,f,indent=2)
        print(f"[SAVED] {args.out_json}")

if __name__ == "__main__":
    main()
