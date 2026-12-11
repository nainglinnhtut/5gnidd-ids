# 5GNIDD: Intrusion Detection and Lightweight Monitoring for 5G Networks

MSc Cybersecurity dissertation project (National College of Ireland, 2025/26, First Class Honours).
Supervisor: Michael Prior.

This repository contains an end-to-end pipeline for machine-learning intrusion detection on the
[5G-NIDD dataset](https://ieee-dataport.org/documents/5g-nidd-comprehensive-network-intrusion-detection-dataset-generated-over-5g-wireless):
model benchmarking under a single-CPU configuration, a FastAPI inference service, traffic replay
against the live API, batch monitoring and a simple drift check.

> **⚠️ Important note on the reported scores (added December 2026)**
>
> After the dissertation was submitted, I found that the benchmark included two **label-derived
> columns as input features**: `Attack Type` and `Attack Tool`. Both take the value `Benign` exactly
> when the label is `Benign`, so they reveal the answer to the model. The row index (`Unnamed: 0`)
> and the Argus sequence number (`Seq`) were also kept and may leak capture order.
>
> **The near-perfect scores below are therefore not valid measures of detection performance.**
> The engineering parts of the project (API serving, replay, monitoring and drift tooling) are
> unaffected. A leak-free re-evaluation is in progress and will replace the table below.
> See [Label leakage](#label-leakage) for details.

## Why this project

Many published results on 5G intrusion datasets report near-perfect accuracy from offline train/test
splits. This project asks a more operational question: **what happens when a model is deployed as a
service on modest hardware and fed traffic replayed from captures, and how would an operator notice
that the traffic has changed?** The leakage found afterwards (see below) is itself a reminder of why
near-perfect offline scores deserve suspicion.

## Pipeline

```
5G-NIDD flows (Argus CSV)
        │  encoding + feature selection
        ▼
Benchmark: 8 ML + 4 DL + AutoML models  ──►  saved pipelines (.joblib / .keras)
  (single-CPU configuration)                         │
                                                     ▼
                     FastAPI service (app.py): /predict, /models, /schema, /health
                                                     ▲
   replay_and_evaluate.py ── replays CSV rows ───────┘
        │  per-row probabilities, latency, labels
        ▼
monitor_aggregate.py (batch statistics) ──► streamlit_app.py (dashboard)
drift_psi.py (PSI / KS between replay slices)
```

## Repository layout

| Path | Purpose |
|---|---|
| `01_ML_Experiments.ipynb` | LogReg, LinearSVM, KNN, RF, ET, GBT, XGBoost |
| `02_DL_Experiments.ipynb` | MLP, 1D-CNN, 1D-CNN-lite, GRU (TensorFlow/Keras) |
| `03_AutoML_Experiments.ipynb` | FLAML AutoML under a strict 1-CPU setting |
| `04_Leaderboard.ipynb` | Consolidated benchmark table and plots |
| `05_Replay_and_Drift_Analysis.ipynb` | Analysis of replay results, PSI and KS checks |
| `train_xgb.py` | XGBoost pipeline with early stopping and threshold tuning |
| `app.py`, `index.html` | FastAPI inference service with a small web UI |
| `client.py`, `sample.json` | Minimal API client and example request |
| `replay_and_evaluate.py` | Replays CSV traffic through the API; writes PR/ROC/threshold files |
| `dataset_to_api.py` | Streams dataset rows to the API |
| `monitor_aggregate.py` | Batch-level monitoring log (probabilities, alerts, latency) |
| `streamlit_app.py` | Monitoring dashboard |
| `drift_psi.py` | PSI and KS drift check between two replay runs |
| `make_test_splits.py` | Builds benign / malicious test files |
| `tools/` | Calibration, confusion-matrix and latency-vs-accuracy plots |
| `results/` | Summary JSON files, monitoring logs and figures |
| `artifacts2/**/bench_*.csv` | Benchmark logs (trained models are not committed) |

## Results as originally reported (affected by label leakage)

Random stratified 80/20 split of the encoded dataset; single-CPU configuration
(`n_jobs=1`, TensorFlow intra/inter-op threads = 1, BLAS/OpenMP threads = 1 for AutoML).
**Accuracy and F1 in this table are inflated by label leakage and should not be cited.**
Training and inference times remain indicative of relative model cost.

| Model | Type | Features | Accuracy | F1 (weighted) | Train time (s) | Inference (ms/sample) |
|:--|:--|--:|--:|--:|--:|--:|
| LogReg | ML | 95 | 1.000000 | 1.000000 | 14.76 | 0.003 |
| XGBoost | ML | 95 | 1.000000 | 1.000000 | 49.62 | 0.006 |
| GBT | ML | 95 | 1.000000 | 1.000000 | 58.96 | 0.012 |
| GRU (tiny) | DL | 108 | 1.000000 | 1.000000 | 370.59 | 0.017 |
| Extra Trees | ML | 95 | 1.000000 | 1.000000 | 506.62 | 0.025 |
| Random Forest | ML | 95 | 1.000000 | 1.000000 | 984.33 | 0.010 |
| FLAML (RF) | AutoML | 95 | 1.000000 | 1.000000 | 1245.19 | 0.004 |
| Linear SVM | ML | 95 | 1.000000 | 1.000000 | 1697.67 | 0.003 |
| MLP | DL | 108 | 0.999992 | 0.999992 | 15.43 | 0.001 |
| 1D-CNN | DL | 108 | 0.999955 | 0.999955 | 22825.09 | 0.091 |
| KNN | ML | 95 | 0.999910 | 0.999910 | 10.96 | 4.808 |
| 1D-CNN (lite) | DL | 108 | 0.973834 | 0.973821 | 83.44 | 0.003 |

The 95 ML features and 108 DL inputs (after one-hot encoding) include the leaking columns.

**Serving performance** (XGBoost through the API, 10,000 replayed rows): end-to-end request
latency p50 ≈ 43 ms, p95 ≈ 62 ms, p99 ≈ 65 ms (HTTP round trip on a laptop, one row per request).
These latency figures are not affected by the leakage.

## Label leakage

| Column | Problem |
|---|---|
| `Attack Type` | `Benign` for every benign row and an attack name for every malicious row: a copy of the label |
| `Attack Tool` | `Benign` for every benign row and `Nmap` / `Hping3` / etc. for malicious rows: a copy of the label |
| `Unnamed: 0` | Row index; rows are grouped by capture, so it can reveal the class |
| `Seq` | Argus sequence number; follows capture order, a likely leak |

**Cause:** the training notebooks dropped only `Label` before training (`X = df.drop(columns=["Label"])`).
Both label-derived columns were then one-hot encoded and used as features.

**Fix (in progress):** drop all four columns, re-run the benchmark, and check for constant columns
and duplicate rows across train and test. Leak-free results will replace the table above.

## What the drift check shows (and what it does not)

`drift_psi.py` compares the distribution of the model's output probabilities between two replay runs.
Between slice A (≈89% attack rows) and slice B (≈54% attack rows), the PSI on predicted probabilities
was **≈ 2.90**, far above the common 0.25 alarm level, while F1 stayed at 1.0 on both slices.

The large PSI reflects a **change in the traffic mix** (attack prevalence), not a failure of the
model. Because of the leakage, the perfect F1 on both slices should also be re-checked with the
leak-free models. The general lesson still holds: an output-distribution monitor raises the alarm
both when the traffic mix changes and when a model degrades, so on its own it cannot tell the two
apart. Separating them, for example with feature-level drift tests, label-free performance
estimates or per-class monitoring, is the next step.

## Limitations

- **Label leakage**, as described above.
- Random split of one dataset: flows from the same capture can appear in both train and test.
  Cross-capture and cross-dataset evaluation is future work.
- Replay sends recorded flow features, not live packets; real-time flow extraction is not included.
- Latency is measured on a single laptop and includes HTTP overhead.

## Running it

```bash
pip install -r requirements.txt

# 1. Get 5G-NIDD from IEEE DataPort and build the encoded CSV (see data/README.md)
# 2. Train models: run notebooks 01–03, or
python train_xgb.py --data Encoded/Encoded.csv --out artifacts2/ml/XGB_new.joblib

# 3. Serve
uvicorn app:app --host 127.0.0.1 --port 8000

# 4. Replay and evaluate
python replay_and_evaluate.py --files Encoded/benign_test.csv BS1_each_attack_csv/BS1_each_attack_csv/SYNFlood1.csv \
    --model XGB_new --limit 5000 --label-col Label --label-pos Malicious \
    --out results/mixed_eval_xgb_new.csv

# 5. Monitor and check drift
python monitor_aggregate.py --in results/mixed_eval_xgb_new.csv --batch-size 1000 --out results/monitor_log.csv
python drift_psi.py --a results/sliceA.csv --b results/sliceB.csv
streamlit run streamlit_app.py
```

## Data and credits

- **Dataset:** 5G-NIDD (Samarakoon et al., University of Oulu), available from IEEE DataPort.
  The dataset is not redistributed here.
- **Preprocessing:** the encoding and feature-selection steps follow the public code of
  L. Yang and A. Shami, "Towards Autonomous Cybersecurity: An Intelligent AutoML Framework for
  Autonomous Intrusion Detection", AutonomousCyber '24 (ACM CCS workshop), 2024,
  doi:10.1145/3689933.3690833. Their notebook is not included in this repository.

## Author

Naing Linn Htut, Dublin, Ireland · [LinkedIn](linkedin.com/in/nainglinnhtut)
