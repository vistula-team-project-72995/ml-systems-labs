"""Print every results/*.csv as a Markdown table, ready to paste into report.md."""
import csv

from studies_common import RESULTS

for name in ["profile_breakdown.csv", "workers_study.csv", "batch_size_study.csv", "scheduler_study.csv",
             "accumulation_gradient_check.csv", "accumulation_study.csv", "resume_study.csv"]:
    path = RESULTS / name
    if not path.exists():
        print(f"(missing {name})\n"); continue
    rows = list(csv.reader(open(path)))
    print(f"### {name}\n| " + " | ".join(rows[0]) + " |\n|" + "---|" * len(rows[0]))
    for r in rows[1:]:
        print("| " + " | ".join(r) + " |")
    print()
