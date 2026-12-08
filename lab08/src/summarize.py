"""Print the result files as Markdown tables, ready to paste into report.md."""
import csv

from q_common import RESULTS


def table(name):
    path = RESULTS / name
    if not path.exists():
        print(f"(missing {name})\n"); return
    rows = list(csv.DictReader(open(path)))
    cols = list(rows[0].keys())
    print(f"### {name}\n| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(str(r[c]) for c in cols) + " |")
    print()


for n in ["manual_quant_tensor.csv", "manual_quant_layers.csv", "manual_quant_accuracy.csv", "variants_full.csv", "calibration_experiment.csv",
          "onnx_validation.csv", "variant_table.csv", "deployment_fit.csv"]:
    table(n)
