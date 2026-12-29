# Retraining Trigger Policy

**Model:** `flexcnn-baseline-onnx-v1` (`lab10/model/baseline.onnx`, Lab 8 test accuracy `92.41%`).

## Trigger Conditions

Automated retraining is initiated when **either** condition is met:

1. **Sustained Input Drift:** A drift alert fires on daily production request windows (`logs/requests.jsonl`) for **3 consecutive days**, where a day triggers an alert if either:
   - Two-sample Kolmogorov-Smirnov test `p < 0.01`, **or**
   - Population Stability Index `PSI > 0.2` (10 quantile bins fitted on the 2,000-image training reference).
2. **Confirmed Accuracy Degradation:** Once delayed ground-truth labels arrive, rolling evaluation accuracy drops by **> 5 percentage points** (> 5% absolute drop) relative to the Lab 8 baseline (`< 87.41%`).

## Execution & Promotion Gate

1. **Data snapshot:** Pull the latest labeled window plus original training split; freeze dataset hash and random seed.
2. **Train & export:** Retrain `FlexCNN`, export to ONNX (opset 17), and verify logit parity against PyTorch (`max diff < 1e-4`).
3. **CI gate:** Candidate model must pass all unit, API, and regression tests (`accuracy >= 90.41%` on the fixed 1,000-image test suite) and stay within latency budget (single-request p95 regression `< 15%`).
4. **Shadow & rollback:** Run candidate in shadow mode for 24 h comparing confidence and latency; promote only after sign-off. Retain the previous `.onnx` artifact and SHA-256 manifest for instant rollback.
5. **Cooldown:** Suppress duplicate drift-triggered retraining for 7 days unless accuracy drops below `87.41%`.
