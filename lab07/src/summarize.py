"""Print the result files as Markdown tables, ready to paste into report.md."""
import csv
import json

from common import RESULTS


def table(name, cols=None):
    path = RESULTS / name
    if not path.exists():
        print(f"(missing {name})\n"); return
    rows = list(csv.DictReader(open(path)))
    cols = cols or list(rows[0].keys())
    print(f"### {name}\n| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(str(r[c]) for c in cols) + " |")
    print()


b = json.loads((RESULTS / "baseline_metrics.json").read_text())
print("### baseline_metrics.json\n| metric | value |\n|---|---|")
for k, v in b.items():
    print(f"| {k} | {round(v, 4) if isinstance(v, float) else v} |")
print()
table("pruning_unstructured.csv")
table("pruning_structured.csv")
table("latency_size.csv", ["model", "sparsity", "nonzero_params", "latency_b1_ms", "latency_b1_p95_ms", "latency_b128_ms", "speedup_b1",
                           "dense_bytes", "gzip_bytes", "csr_bytes", "test_acc", "note"])
table("fc1_microbenchmark.csv")
table("distillation_runs.csv")
table("distillation_summary.csv")
table("efficiency_summary.csv")
