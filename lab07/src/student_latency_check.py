"""Lab 7, control experiment for single-sample latency.
The plain and the distilled student have the IDENTICAL architecture, so their latency must be identical. In the first
measurement they differed by up to 56% at batch 1 (and the order flipped between two runs) while batch 128 agreed. This
script measures, 5 times each and in alternating order: the baseline, both trained students (freshly loaded every time)
and a student with random weights, to show how much of the single-sample latency is measurement artefact."""
import csv
import statistics

from common import RESULTS, latency_ms, load_model, make_student, set_seed

rows = []
for rep in range(1, 6):
    names = ["baseline", "student_plain_s42", "student_kd_s42"] if rep % 2 else ["student_kd_s42", "student_plain_s42", "baseline"]
    for name in names:
        lat, p95 = latency_ms(load_model(name), 1, repeats=300)
        rows.append(dict(repeat=rep, model=name, latency_b1_ms=round(lat, 4), p95_ms=round(p95, 4)))
    set_seed(rep)
    lat, p95 = latency_ms(make_student().eval(), 1, repeats=300)
    rows.append(dict(repeat=rep, model="student_random_weights", latency_b1_ms=round(lat, 4), p95_ms=round(p95, 4)))
with open(RESULTS / "student_latency_check.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

print("single-sample latency (ms, 1 thread), 5 fresh loads each")
for name in ["baseline", "student_plain_s42", "student_kd_s42", "student_random_weights"]:
    v = [r["latency_b1_ms"] for r in rows if r["model"] == name]
    print(f"{name:<24} median {statistics.median(v):.4f}   min {min(v):.4f}   max {max(v):.4f}   values {v}")
stu = [r["latency_b1_ms"] for r in rows if r["model"].startswith("student")]
print(f"all student measurements: median {statistics.median(stu):.4f} ms, min {min(stu):.4f}, max {max(stu):.4f}")
