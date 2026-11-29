"""Print every results/*.csv as a Markdown table, ready to paste into report.md."""
import csv

from common import RESULTS_DIR

FILES = ["gradient_check.csv", "moons_speed.csv", "tensor_inspection.csv", "eager_vs_compiled.csv", "contiguity.csv"]

for name in FILES:
    path = RESULTS_DIR / name
    if not path.exists():
        print(f"(missing {name})\n")
        continue
    with open(path) as fh:
        rows = list(csv.reader(fh))
    print(f"### {name}")
    print("| " + " | ".join(rows[0]) + " |")
    print("|" + "---|" * len(rows[0]))
    for r in rows[1:]:
        print("| " + " | ".join(r) + " |")
    print()
