"""Lab 7, task 1: train the oversized baseline CNN (about 1M parameters) on Fashion-MNIST and record
accuracy, parameters, size and latency."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (EPOCHS, RESULTS, FlexCNN, accuracy, latency_ms, load_fashion, macs, n_params, save_model,
                    set_seed, size_report, train)

set_seed(42)
data = load_fashion()
model = FlexCNN()
hist, secs = train(model, data, EPOCHS["baseline"], lr=0.05, wd=5e-4, tag="baseline")
lat1, p95 = latency_ms(model, 1)
lat128, _ = latency_ms(model, 128, repeats=30)
m = dict(parameters=n_params(model), macs=macs(model), val_acc=hist[-1]["val_acc"], test_acc=accuracy(model, data["Xte"], data["yte"]),
         train_time_s=secs, epochs=EPOCHS["baseline"], latency_b1_ms=lat1, latency_b1_p95_ms=p95, latency_b128_ms=lat128, **size_report(model))
(RESULTS / "baseline_metrics.json").write_text(json.dumps(m, indent=2))
save_model(model, "baseline")
print(json.dumps(m, indent=2))

plt.figure(figsize=(5.5, 3.6))
plt.plot([h["epoch"] for h in hist], [h["val_acc"] for h in hist], marker="o", label="validation accuracy")
plt.xlabel("epoch"); plt.ylabel("accuracy"); plt.title(f"Baseline CNN ({m['parameters']:,} parameters)"); plt.legend(); plt.tight_layout()
plt.savefig(RESULTS / "baseline_training.png", dpi=130)
