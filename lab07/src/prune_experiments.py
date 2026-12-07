"""Lab 7, task 2: magnitude pruning of the baseline.
  * unstructured, GLOBAL and LAYER-WISE, sparsity in [0, .25, .5, .75, .9, .95], fine-tuned 3 epochs with the mask fixed
  * structured: remove whole conv filters by L2 norm at [10%, 25%, 50%] (a physically narrower network), fine-tuned 3 epochs
Accuracy is measured right after pruning (no fine-tuning) and after fine-tuning."""
import copy
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (EPOCHS, PRUNABLE, RESULTS, accuracy, load_fashion, load_model, make_masks, apply_masks, n_nonzero,
                    n_params, prunable_zero_fraction, prune_filters, save_model, set_seed, train, zero_filters, logits_of)

SPARSITIES, FRACTIONS, FT_LR = [0.0, 0.25, 0.5, 0.75, 0.9, 0.95], [0.10, 0.25, 0.50], 0.01
set_seed(42)
data = load_fashion()
base = load_model("baseline")
base_weights = sum(base.state_dict()[n].numel() for n in PRUNABLE)
test = lambda m: accuracy(m, data["Xte"], data["yte"])
base_acc = test(base)
print(f"baseline test accuracy {base_acc:.4f}")

rows, done = [], {}
for mode in ["global", "layerwise"]:
    for s in SPARSITIES:
        if s == 0.0 and 0.0 in done:                      # sparsity 0 is identical for both modes: reuse it
            rows.append(dict(done[0.0], mode=mode)); continue
        model = copy.deepcopy(base)
        masks = make_masks(model, mode, s)
        apply_masks(model, masks)
        acc_before, val_before = test(model), accuracy(model, data["Xva"], data["yva"])
        hist, secs = train(model, data, EPOCHS["finetune"], FT_LR, masks=masks, tag=f"{mode} {s}")
        row = dict(mode=mode, target_sparsity=s, measured_sparsity=round(prunable_zero_fraction(model), 4), nonzero_params=n_nonzero(model),
                   val_acc_no_finetune=round(val_before, 4), test_acc_no_finetune=round(acc_before, 4),
                   val_acc_finetuned=round(hist[-1]["val_acc"], 4), test_acc_finetuned=round(test(model), 4), finetune_time_s=round(secs, 1))
        assert row["measured_sparsity"] >= s - 0.005, "mask was not kept fixed during fine-tuning"
        save_model(model, f"{mode}_{int(round(s * 100))}")
        rows.append(row)
        if s == 0.0:
            done[0.0] = row
        print(row, flush=True)
with open(RESULTS / "pruning_unstructured.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

srows = []
for f in FRACTIONS:
    model = prune_filters(base, f)
    equiv = (logits_of(model, data["Xte"][:512]) - logits_of(zero_filters(base, f), data["Xte"][:512])).abs().max().item()
    assert equiv < 1e-4, f"narrow network differs from zeroed-filter network by {equiv}"
    acc_before, val_before = test(model), accuracy(model, data["Xva"], data["yva"])
    hist, secs = train(model, data, EPOCHS["finetune"], FT_LR, tag=f"structured {f}")
    weights = sum(model.state_dict()[n].numel() for n in PRUNABLE)
    row = dict(filters_removed=f"{int(f * 100)}%", channels=f"{model.spec['c1']}-{model.spec['c2']}-{model.spec['c3']}", parameters=n_params(model),
               weights_removed=round(1 - weights / base_weights, 4), equivalence_max_abs_diff=f"{equiv:.1e}", val_acc_no_finetune=round(val_before, 4), test_acc_no_finetune=round(acc_before, 4),
               val_acc_finetuned=round(hist[-1]["val_acc"], 4), test_acc_finetuned=round(test(model), 4), finetune_time_s=round(secs, 1))
    save_model(model, f"structured_{int(f * 100)}")
    srows.append(row); print(row, flush=True)
with open(RESULTS / "pruning_structured.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(srows[0].keys())); w.writeheader(); w.writerows(srows)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for mode, color in [("global", "tab:blue"), ("layerwise", "tab:orange")]:
    r = [x for x in rows if x["mode"] == mode]
    xs = [x["measured_sparsity"] for x in r]
    ax[0].plot(xs, [x["test_acc_finetuned"] for x in r], "-o", color=color, label=f"{mode}, after 3 epochs fine-tuning")
    ax[0].plot(xs, [x["test_acc_no_finetune"] for x in r], "--x", color=color, alpha=0.6, label=f"{mode}, right after pruning")
ax[0].plot([x["weights_removed"] for x in srows], [x["test_acc_finetuned"] for x in srows], "-s", color="tab:green", label="structured (filters), fine-tuned")
ax[0].plot([x["weights_removed"] for x in srows], [x["test_acc_no_finetune"] for x in srows], "--x", color="tab:green", alpha=0.6, label="structured, right after pruning")
ax[0].axhline(base_acc, color="grey", ls=":", label="dense baseline")
ax[0].set(xlabel="fraction of weights removed (sparsity)", ylabel="test accuracy", title="Accuracy vs sparsity")
ax[0].legend(fontsize=7)
lo = min(x["test_acc_finetuned"] for x in rows + srows) - 0.01
ax[1].plot([x["measured_sparsity"] for x in rows if x["mode"] == "global"], [x["test_acc_finetuned"] for x in rows if x["mode"] == "global"], "-o", color="tab:blue", label="global")
ax[1].plot([x["measured_sparsity"] for x in rows if x["mode"] == "layerwise"], [x["test_acc_finetuned"] for x in rows if x["mode"] == "layerwise"], "-o", color="tab:orange", label="layer-wise")
ax[1].plot([x["weights_removed"] for x in srows], [x["test_acc_finetuned"] for x in srows], "-s", color="tab:green", label="structured")
hi = max([base_acc] + [x["test_acc_finetuned"] for x in rows + srows]) + 0.005
ax[1].axhline(base_acc, color="grey", ls=":"); ax[1].set_ylim(lo, hi)
ax[1].set(xlabel="fraction of weights removed (sparsity)", ylabel="test accuracy", title="Zoom: after fine-tuning"); ax[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(RESULTS / "sparsity_curves.png", dpi=130)
