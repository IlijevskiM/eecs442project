"""Combine every results/runs/*.csv into results/results.csv and print a table.

Usage (from the repo root): python src/merge_results.py
"""
import csv
import glob

rows = []
for path in sorted(glob.glob("results/runs/*.csv")):
    with open(path, newline="") as f:
        rows.extend(csv.DictReader(f))
if not rows:
    raise SystemExit("No files in results/runs/ yet.")

for r in rows:  # older runs were saved before the res column existed
    if not r.get("res"):
        r["res"] = "518 (DAv2 default)" if r["model"].startswith("DAv2") else "504"

fields = []
for r in rows:
    fields += [k for k in r if k not in fields]
rows.sort(key=lambda r: (r["dataset"], r["model"], r.get("res") or "504", int(r["num_views"]), int(r["spacing"])))

with open("results/results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)

show = ["dataset", "model", "res", "num_views", "spacing", "abs_rel", "rmse", "delta1", "ms_per_frame"]
for extra in ("corrupt", "abs_rel_near", "abs_rel_far", "peak_mem_gb"):  # sweep-only columns, shown once they exist
    if any(r.get(extra) for r in rows):
        show.append(extra)
widths = {c: max(len(c), *(len(str(r.get(c, ""))) for r in rows)) for c in show}
print("  ".join(c.ljust(widths[c]) for c in show))
for r in rows:
    print("  ".join(str(r.get(c, "")).ljust(widths[c]) for c in show))
print(f"\nWrote results/results.csv ({len(rows)} rows)")
