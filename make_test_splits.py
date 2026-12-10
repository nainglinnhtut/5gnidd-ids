# save as make_test_splits.py and run with:  python make_test_splits.py
import pandas as pd

SRC = "Encoded/Encoded.csv"

df = pd.read_csv(SRC, low_memory=False)

# Normalize label text just in case
df["Label"] = df["Label"].astype(str).str.strip()

benign   = df[df["Label"].str.lower() == "benign"].copy()
malicious= df[df["Label"].str.lower() == "malicious"].copy()

print("Counts -> benign:", len(benign), "malicious:", len(malicious))

benign_out    = "Encoded/benign_test.csv"
malicious_out = "Encoded/malicious_test.csv"
benign.to_csv(benign_out, index=False)
malicious.to_csv(malicious_out, index=False)
print("Saved:", benign_out, malicious_out)
