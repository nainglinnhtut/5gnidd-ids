# Data

The 5G-NIDD dataset is not included in this repository. Download it from IEEE DataPort:
https://ieee-dataport.org/documents/5g-nidd-comprehensive-network-intrusion-detection-dataset-generated-over-5g-wireless

Expected local layout (all ignored by git):

```
Encoded/Encoded.csv                 # encoded flow features with a 'Label' column
Encoded/benign_test.csv             # created by make_test_splits.py
Encoded/malicious_test.csv          # created by make_test_splits.py
BS1_each_attack_csv/BS1_each_attack_csv/<Attack>1.csv# per-attack captures from base station 1, used for replay
```

Encoding and feature selection follow the public code of Yang and Shami (AutonomousCyber '24);
see the main README for the citation.
