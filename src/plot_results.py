"""Plots for the KITTI views sweep, read from results/results.csv.

Usage (from the repo root, after merge_results.py): python src/plot_results.py

Writes:
  figures/sweep_accuracy_vs_time.png   main plot: depth error vs. time per frame for every setting
  figures/sweep_error_vs_views.png     depth error vs. number of frames, per model and spacing
  figures/sweep_near_far.png           how much extra frames help nearer vs. farther points
  figures/sweep_damaged_frame.png      stretch goal: DA3-Large with a damaged test frame (only if those runs exist)
and prints the cheapest setting that matches single-view DA3-Large.
"""
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

MODELS = [("DA3-SMALL", "DA3-Small", "#2a78d6"), ("DA3-BASE", "DA3-Base", "#eb6834"), ("DA3-LARGE-1.1", "DA3-Large", "#1baf7a")]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
})


def load():
    with open("results/results.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["dataset"] == "kitti_sweep" and not r.get("corrupt")]
    for r in rows:
        r["n"], r["s"] = int(r["num_views"]), int(r["spacing"])
        for k in ("abs_rel", "delta1", "ms_per_frame", "abs_rel_near", "abs_rel_far", "peak_mem_gb"):
            r[k] = float(r[k])
    return rows


def series(rows, model, spacing):
    """Points for one model and spacing, ordered by views; the 1-view run is shared by both spacings."""
    pts = [r for r in rows if r["model"] == model and (r["n"] == 1 or r["s"] == spacing)]
    return sorted(pts, key=lambda r: r["n"])


def title(ax, text, sub):
    ax.set_title(text, loc="left", fontsize=13, fontweight="bold", color=INK, pad=22)
    ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=10, color=INK2, va="bottom")


def plot_accuracy_vs_time(rows):
    fig, ax = plt.subplots(figsize=(9, 5.6))
    ref = next(r for r in rows if r["model"] == "DA3-LARGE-1.1" and r["n"] == 1)
    ax.axhline(ref["abs_rel"], color=INK2, lw=1, ls=(0, (4, 4)), zorder=1)
    ax.text(3150, ref["abs_rel"] + 0.0004, "single-view DA3-Large", color=INK2, fontsize=9, ha="right", va="bottom")
    # Callout: the cheapest setting that beats single-view DA3-Large
    pick = min((r for r in rows if r["abs_rel"] < ref["abs_rel"] and r["model"] != ref["model"]),
               key=lambda r: (round(r["ms_per_frame"], -1), r["abs_rel"]))
    name = dict((m, l) for m, l, _ in MODELS)[pick["model"]]
    ax.annotate(f"{name}, {pick['n']} frames: lower error than\nsingle-view DA3-Large at about the same\n"
                f"speed ({pick['ms_per_frame']:.0f} vs. {ref['ms_per_frame']:.0f} ms) and less memory "
                f"({pick['peak_mem_gb']:.1f} vs. {ref['peak_mem_gb']:.1f} GB)",
                (pick["ms_per_frame"], pick["abs_rel"]), xytext=(52, 0.0925), fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=1, shrinkB=6))
    for model, label, color in MODELS:
        for spacing, ls, face in ((5, "-", color), (1, (0, (3, 2)), SURFACE)):
            pts = series(rows, model, spacing)
            x, y = [r["ms_per_frame"] for r in pts], [r["abs_rel"] for r in pts]
            ax.plot(x, y, ls=ls, color=color, lw=2, zorder=2)
            ax.scatter(x, y, s=46, color=face, edgecolor=color, linewidth=2, zorder=3)
            if spacing == 5:
                for r in pts:
                    ax.annotate(f"{r['n']}", (r["ms_per_frame"], r["abs_rel"]), xytext=(0, -16), textcoords="offset points",
                                ha="center", fontsize=8.5, color=INK2)
                ax.annotate(label, (x[-1], y[-1]), xytext=(10, 0), textcoords="offset points", va="center",
                            fontsize=10, fontweight="bold", color=INK)
    ax.set_xscale("log")
    ax.set_xticks([50, 100, 200, 500, 1000, 2000])
    ax.set_xticklabels(["50", "100", "200", "500", "1,000", "2,000"])
    ax.set_xlim(45, 3200)
    ax.set_ylim(0.086, 0.128)
    ax.set_xlabel("Time per test frame (ms, log scale) → slower")
    ax.set_ylabel("AbsRel (lower is better)")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=INK2, lw=2, marker="o", markerfacecolor=INK2, label="Spacing 5 (0.5 s between frames)"),
               Line2D([], [], color=INK2, lw=2, ls=(0, (3, 2)), marker="o", markerfacecolor=SURFACE, label="Spacing 1 (0.1 s)")]
    handles += [Line2D([], [], color=c, lw=2, label=l) for _, l, c in MODELS]
    ax.legend(handles=handles, frameon=False, fontsize=9, loc="upper right")
    title(ax, "Extra frames lower DA3's error on KITTI, at a time cost",
          "Each point is one setting; numbers under the solid line are frames seen. 573 KITTI test frames, V100 GPU.")
    fig.tight_layout()
    fig.savefig("figures/sweep_accuracy_vs_time.png", dpi=200)
    plt.close(fig)


def plot_error_vs_views(rows):
    fig, ax = plt.subplots(figsize=(8, 5))
    for model, label, color in MODELS:
        for spacing, ls, face in ((5, "-", color), (1, (0, (3, 2)), SURFACE)):
            pts = series(rows, model, spacing)
            ax.plot([r["n"] for r in pts], [r["abs_rel"] for r in pts], ls=ls, color=color, lw=2, marker="o",
                    markersize=7, markerfacecolor=face, markeredgewidth=2)
        last = series(rows, model, 5)[-1]
        ax.annotate(label, (8, last["abs_rel"]), xytext=(10, 0), textcoords="offset points", va="center",
                    fontsize=10, fontweight="bold", color=INK)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8])
    ax.set_xticklabels(["1", "2", "4", "8"])
    ax.set_xlim(0.85, 11)
    ax.set_xlabel("Frames DA3 sees (test frame + earlier frames)")
    ax.set_ylabel("AbsRel (lower is better)")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=INK2, lw=2, marker="o", markerfacecolor=INK2, label="Spacing 5"),
                       Line2D([], [], color=INK2, lw=2, ls=(0, (3, 2)), marker="o", markerfacecolor=SURFACE, label="Spacing 1")],
              frameon=False, fontsize=9, loc="upper right")
    title(ax, "Most of the gain comes from the first extra frame",
          "Wider spacing helps more than more frames: 4 frames at spacing 5 ≈ 8 frames at spacing 1.")
    fig.tight_layout()
    fig.savefig("figures/sweep_error_vs_views.png", dpi=200)
    plt.close(fig)


def plot_near_far(rows):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    labels, near, far = [], [], []
    for model, label, _ in MODELS:
        one = next(r for r in rows if r["model"] == model and r["n"] == 1)
        best = next(r for r in rows if r["model"] == model and r["n"] == 8 and r["s"] == 5)
        labels.append(label)
        near.append(100 * (1 - best["abs_rel_near"] / one["abs_rel_near"]))
        far.append(100 * (1 - best["abs_rel_far"] / one["abs_rel_far"]))
    x = range(len(labels))
    w = 0.36
    b1 = ax.bar([i - w / 2 - 0.01 for i in x], near, w, color="#9b9a94", label="Near points (< 20 m)")
    b2 = ax.bar([i + w / 2 + 0.01 for i in x], far, w, color="#52514e", label="Far points (≥ 20 m)")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, f"{b.get_height():.0f}%", ha="center",
                    fontsize=9, color=INK)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("AbsRel reduction, 1 → 8 frames (%)")
    ax.set_ylim(0, max(near + far) * 1.25)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    title(ax, "Extra frames help near and far points by similar amounts",
          "Reduction in AbsRel from 1 frame to 8 frames at spacing 5, split by true distance.")
    fig.tight_layout()
    fig.savefig("figures/sweep_near_far.png", dpi=200)
    plt.close(fig)


def plot_damaged_frame(rows_clean):
    """DA3-Large, spacing 5: error vs. frames with a clean vs. damaged test frame."""
    with open("results/results.csv", newline="") as f:
        dmg = [r for r in csv.DictReader(f) if r["dataset"] == "kitti_sweep" and r.get("corrupt")]
    dmg = [r for r in dmg if r["model"] == "DA3-LARGE-1.1"]
    if not dmg:
        return False
    for r in dmg:
        r["n"], r["abs_rel"] = int(r["num_views"]), float(r["abs_rel"])
    fig, ax = plt.subplots(figsize=(8, 5))
    conds = [("", "Clean", "#1baf7a", "o"), ("blur", "Blurred", "#eda100", "s"),
             ("dark", "Dark", "#e87ba4", "D"), ("jpeg", "Heavy JPEG", "#6250d6", "^")]
    ends = []
    for key, label, color, marker in conds:
        pts = series(rows_clean, "DA3-LARGE-1.1", 5) if key == "" else sorted(
            [r for r in dmg if r["corrupt"] == key], key=lambda r: r["n"])
        if not pts:
            continue
        ax.plot([r["n"] for r in pts], [r["abs_rel"] for r in pts], color=color, lw=2, marker=marker, markersize=7)
        ends.append([pts[-1]["abs_rel"], label])
    ends.sort()
    gap = 0.0026  # minimum vertical distance between end labels, in AbsRel units
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
    for y, label in ends:
        ax.annotate(label, (8, y), xytext=(10, 0), textcoords="offset points", va="center",
                    fontsize=10, fontweight="bold", color=INK)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8])
    ax.set_xticklabels(["1", "2", "4", "8"])
    ax.set_xlim(0.85, 12)
    ax.set_xlabel("Frames DA3 sees (only the test frame is damaged)")
    ax.set_ylabel("AbsRel (lower is better)")
    title(ax, "Clean earlier frames repair blur and darkness, but not heavy JPEG",
          "DA3-Large, spacing 5, 573 KITTI test frames; only the test frame is damaged.")
    fig.tight_layout()
    fig.savefig("figures/sweep_damaged_frame.png", dpi=200)
    plt.close(fig)
    return True


def cheapest_match(rows):
    ref = next(r for r in rows if r["model"] == "DA3-LARGE-1.1" and r["n"] == 1)
    ok = [r for r in rows if r["abs_rel"] <= ref["abs_rel"] and not (r["model"] == ref["model"] and r["n"] == 1)]
    best = min(ok, key=lambda r: r["ms_per_frame"])
    print(f"Single-view DA3-Large: AbsRel {ref['abs_rel']:.4f}, {ref['ms_per_frame']:.0f} ms, {ref['peak_mem_gb']} GB")
    print(f"Cheapest setting at least as accurate: {best['model']} with {best['n']} frames, spacing {best['s']}: "
          f"AbsRel {best['abs_rel']:.4f}, {best['ms_per_frame']:.0f} ms, {best['peak_mem_gb']} GB")


if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    rows = load()
    plot_accuracy_vs_time(rows)
    plot_error_vs_views(rows)
    plot_near_far(rows)
    damaged = plot_damaged_frame(rows)
    cheapest_match(rows)
    print("Saved figures/sweep_accuracy_vs_time.png, figures/sweep_error_vs_views.png, figures/sweep_near_far.png"
          + (", figures/sweep_damaged_frame.png" if damaged else ""))
