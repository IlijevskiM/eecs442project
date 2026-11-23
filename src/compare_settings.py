"""Which differences in the KITTI views sweep are reliable?

Two settings are scored on the same 573 frames, so they can be compared frame by frame.
For each comparison this reports:
  - the change in mean AbsRel (negative = the second setting is better),
  - a 95% confidence interval from a bootstrap that resamples whole drives (frames from the
    same drive are similar, so resampling single frames would overstate certainty),
  - the share of frames where the second setting is better,
  - a Wilcoxon signed-rank p-value on the per-frame differences.
A difference counts as reliable when its confidence interval doesn't include 0.

Usage (from the repo root, after the sweep): python src/compare_settings.py
Writes results/comparisons.csv and prints a table.
"""
import csv
import glob
import os
import re

import numpy as np

MODELS = ["DA3-SMALL", "DA3-BASE", "DA3-LARGE-1.1"]
N_BOOT = 5000


def load_runs():
    """{(model, views, spacing, corrupt): {image: row}} from results/per_image/kitti-sweep_*.csv"""
    runs = {}
    pat = re.compile(r"kitti-sweep_(.+)_v(\d+)_s(\d+)_res-native(?:_(blur|dark|jpeg))?\.csv$")
    for path in glob.glob("results/per_image/kitti-sweep_*.csv"):
        m = pat.search(os.path.basename(path))
        if not m:
            continue
        model, n, s, corrupt = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4) or ""
        with open(path, newline="") as f:
            runs[(model, n, s, corrupt)] = {r["image"]: r for r in csv.DictReader(f)}
    return runs


def compare(a, b, rng):
    """Paired comparison of run b vs. run a on their shared frames."""
    keys = sorted(set(a) & set(b))
    diff = np.array([float(b[k]["abs_rel"]) - float(a[k]["abs_rel"]) for k in keys])
    drives = np.array([a[k]["drive"] for k in keys])
    groups = [np.flatnonzero(drives == d) for d in np.unique(drives)]
    boot = np.empty(N_BOOT)
    for i in range(N_BOOT):  # resample drives, keep all frames of each chosen drive
        pick = rng.integers(0, len(groups), len(groups))
        boot[i] = diff[np.concatenate([groups[j] for j in pick])].mean()
    lo, hi = np.percentile(boot, [2.5, 97.5])
    try:
        from scipy.stats import wilcoxon

        p = float(wilcoxon(diff).pvalue)
    except Exception:
        p = float("nan")
    return {
        "frames": len(keys),
        "drives": len(groups),
        "abs_rel_a": float(np.mean([float(a[k]["abs_rel"]) for k in keys])),
        "abs_rel_b": float(np.mean([float(b[k]["abs_rel"]) for k in keys])),
        "change": float(diff.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "share_b_better": float(np.mean(diff < 0)),
        "wilcoxon_p": p,
        "reliable": "yes" if hi < 0 or lo > 0 else "no",
    }


def comparisons(runs):
    """(label, run a, run b): b is compared against a."""
    out = []
    short = {"DA3-SMALL": "Small", "DA3-BASE": "Base", "DA3-LARGE-1.1": "Large"}
    for m in MODELS:
        for s in (1, 5):
            for n in (2, 4, 8):
                out.append((f"{short[m]}: 1 -> {n} frames (spacing {s})", (m, 1, 1, ""), (m, n, s, "")))
        for s in (1, 5):
            out.append((f"{short[m]}: 2 -> 4 frames (spacing {s})", (m, 2, s, ""), (m, 4, s, "")))
            out.append((f"{short[m]}: 4 -> 8 frames (spacing {s})", (m, 4, s, ""), (m, 8, s, "")))
        for n in (2, 4, 8):
            out.append((f"{short[m]}: spacing 1 -> 5 ({n} frames)", (m, n, 1, ""), (m, n, 5, "")))
    out.append(("Large 1 frame -> Base 2 frames (spacing 5)", ("DA3-LARGE-1.1", 1, 1, ""), ("DA3-BASE", 2, 5, "")))
    out.append(("Large 1 frame -> Base 2 frames (spacing 1)", ("DA3-LARGE-1.1", 1, 1, ""), ("DA3-BASE", 2, 1, "")))
    out.append(("Large: 8 frames spacing 1 -> 4 frames spacing 5", ("DA3-LARGE-1.1", 8, 1, ""), ("DA3-LARGE-1.1", 4, 5, "")))
    L = "DA3-LARGE-1.1"
    for c in ("blur", "dark", "jpeg"):  # stretch goal, if run
        for n in (2, 4, 8):
            out.append((f"Large, {c} test frame: 1 -> {n} frames (spacing 5)", (L, 1, 5, c), (L, n, 5, c)))
        out.append((f"Large, {c} test frame: 2 -> 4 frames (spacing 5)", (L, 2, 5, c), (L, 4, 5, c)))
        out.append((f"Large, {c} test frame: 4 -> 8 frames (spacing 5)", (L, 4, 5, c), (L, 8, 5, c)))
        out.append((f"Large, {c} test frame: 2 -> 8 frames (spacing 5)", (L, 2, 5, c), (L, 8, 5, c)))
        out.append((f"Large: clean 1 frame -> {c} test frame + 7 clean (spacing 5)", (L, 1, 1, ""), (L, 8, 5, c)))
    return [(label, a, b) for label, a, b in out if a in runs and b in runs]


def main():
    runs = load_runs()
    if not runs:
        raise SystemExit("No results/per_image/kitti-sweep_*.csv files found. Run the sweep first.")
    rng = np.random.default_rng(0)
    rows = []
    for label, a, b in comparisons(runs):
        rows.append({"comparison": label, **compare(runs[a], runs[b], rng)})
    os.makedirs("results", exist_ok=True)
    with open("results/comparisons.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    width = max(len(r["comparison"]) for r in rows)
    print(f"{'comparison'.ljust(width)}  AbsRel a -> b      change   95% CI               b better  reliable")
    for r in rows:
        print(f"{r['comparison'].ljust(width)}  {r['abs_rel_a']:.4f} -> {r['abs_rel_b']:.4f}  {r['change']:+.4f}  "
              f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]  {100 * r['share_b_better']:5.1f}%    {r['reliable']}")
    print(f"\n{rows[0]['frames']} frames from {rows[0]['drives']} drives; {N_BOOT} bootstrap resamples of drives.")
    print("Wrote results/comparisons.csv")


if __name__ == "__main__":
    main()
