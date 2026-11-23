"""Failure (and success) cases from the KITTI views sweep, rendered for the slides.

Uses the per-frame scores in results/per_image/ to pick frames, then reruns DA3-Large
on just those frames for two settings and saves side-by-side figures:
  clean_worse     clean test frame, 1 -> 8 frames (spacing 5): frames that got worse
  clean_better    clean test frame, 1 -> 8 frames (spacing 5): frames that improved most
  jpeg_worse      JPEG-damaged test frame, 2 -> 8 frames (spacing 5): frames that got worse

Each figure stacks: the test frame DA3 saw, the LiDAR ground truth, the two predictions
(with that frame's AbsRel), and a map of how the error changed at every LiDAR point
(red = the second setting is worse there, blue = better).

Usage (from the repo root, inside a Great Lakes GPU job):
  python src/failure_cases.py            # 3 frames per category
  python src/failure_cases.py --top 5
Writes figures/failures/<category>_<k>.png and results/failure_cases.csv
"""
import argparse
import csv
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_single as E  # noqa: E402
import sweep_kitti as SW  # noqa: E402

MODEL = "DA3-LARGE-1.1"
CATEGORIES = {
    # name: (setting a, setting b, pick frames where b - a is largest (worse) or smallest (better))
    "clean_worse": ((1, 1, ""), (8, 5, ""), "worse"),
    "clean_better": ((1, 1, ""), (8, 5, ""), "better"),
    "jpeg_worse": ((2, 5, "jpeg"), (8, 5, "jpeg"), "worse"),
}
INK, INK2, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"


def per_image(n, s, corrupt):
    name = f"results/per_image/kitti-sweep_{MODEL}_v{n}_s{s}_res-native" + (f"_{corrupt}" if corrupt else "") + ".csv"
    with open(name, newline="") as f:
        return {r["image"]: r for r in csv.DictReader(f)}


def pick(a, b, mode, top):
    ra, rb = per_image(*a), per_image(*b)
    keys = sorted(set(ra) & set(rb))
    change = {k: float(rb[k]["abs_rel"]) - float(ra[k]["abs_rel"]) for k in keys}
    order = sorted(keys, key=lambda k: change[k], reverse=(mode == "worse"))
    return [(k, ra[k]["drive"], int(ra[k]["frame"]), float(ra[k]["abs_rel"]), float(rb[k]["abs_rel"])) for k in order[:top]]


def predict(model, folder, t, n, s, corrupt, gt):
    imgs = [np.array(Image.open(SW.frame_path(folder, f)).convert("RGB")) for f in SW.earlier_frames(t, n, s)]
    if corrupt:
        imgs[0] = SW.corrupt(imgs[0], corrupt)
    pred = E.resize(model(imgs)[0], gt.shape)
    mask = E.eval_mask("kitti", gt)
    aligned = E.align(pred, gt, mask, model.space, E.MAX_DEPTH["kitti"])
    return imgs[0], aligned, mask


def setting_name(n, s, corrupt):
    base = "1 frame" if n == 1 else f"{n} frames, spacing {s}"
    return base + (f" ({corrupt} test frame)" if corrupt else "")


def render(path, img, gt, mask, pa, pb, label_a, label_b, err_a, err_b):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from scipy.ndimage import maximum_filter

    cmap_div = LinearSegmentedColormap.from_list("change", ["#2a78d6", "#f0efec", "#e34948"])
    shown = np.where(mask, gt, 0.0)
    shown = np.where(maximum_filter(shown, size=5) > 0, maximum_filter(shown, size=5), np.nan)
    vmax = np.nanpercentile(shown, 98)
    ys, xs = np.nonzero(mask)
    rel_a = np.abs(pa[mask] - gt[mask]) / gt[mask]
    rel_b = np.abs(pb[mask] - gt[mask]) / gt[mask]
    delta = rel_b - rel_a
    lim = max(np.percentile(np.abs(delta), 98), 1e-3)

    fig = plt.figure(figsize=(11, 13), facecolor=SURFACE, constrained_layout=True)
    gs = fig.add_gridspec(5, 2, width_ratios=[40, 1])
    ax = [fig.add_subplot(gs[i, 0]) for i in range(5)]
    ax[0].imshow(img); ax[0].set_title("Test frame DA3 saw", loc="left", color=INK)
    ax[1].imshow(shown, vmin=0, vmax=vmax, cmap="viridis"); ax[1].set_title("Ground truth (LiDAR points, enlarged)", loc="left", color=INK)
    im = ax[2].imshow(pa, vmin=0, vmax=vmax, cmap="viridis"); ax[2].set_title(f"{label_a}: AbsRel {err_a:.3f}", loc="left", color=INK)
    ax[3].imshow(pb, vmin=0, vmax=vmax, cmap="viridis"); ax[3].set_title(f"{label_b}: AbsRel {err_b:.3f}", loc="left", color=INK)
    ax[4].imshow(np.mean(img, axis=2), cmap="gray", alpha=0.35)
    sc = ax[4].scatter(xs, ys, c=delta, s=4, cmap=cmap_div, vmin=-lim, vmax=lim, linewidths=0)
    ax[4].set_xlim(0, img.shape[1]); ax[4].set_ylim(img.shape[0], 0)
    ax[4].set_title("Change in error at each LiDAR point (red = worse, blue = better)", loc="left", color=INK)
    for a in ax:
        a.axis("off")
    fig.colorbar(im, cax=fig.add_subplot(gs[1:4, 1]), label="depth (m)")
    fig.colorbar(sc, cax=fig.add_subplot(gs[4, 1]), label="change in rel. error")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--top", type=int, default=3, help="frames per category")
    args = ap.parse_args()

    gts = np.load(os.path.join(E.KITTI_DIR, "splits/eigen/gt_depths.npz"), allow_pickle=True)["data"]
    model = SW.DA3Sweep(MODEL, "native")
    os.makedirs("figures/failures", exist_ok=True)
    log = []
    for cat, (a, b, mode) in CATEGORIES.items():
        try:
            chosen = pick(a, b, mode, args.top)
        except FileNotFoundError as e:
            print(f"Skipping {cat}: {e}")
            continue
        for i, (key, folder, t, err_a, err_b) in enumerate(chosen):
            gt = gts[int(key.split("_")[1])].astype(np.float32)
            img, pa, mask = predict(model, folder, t, *a, gt)
            _, pb, _ = predict(model, folder, t, *b, gt)
            path = f"figures/failures/{cat}_{i}.png"
            render(path, img, gt, mask, pa, pb, setting_name(*a), setting_name(*b), err_a, err_b)
            log.append({"category": cat, "rank": i, "image": key, "drive": folder, "frame": t,
                        "setting_a": setting_name(*a), "abs_rel_a": round(err_a, 4),
                        "setting_b": setting_name(*b), "abs_rel_b": round(err_b, 4),
                        "change": round(err_b - err_a, 4), "figure": path})
            print(f"{cat} #{i}: {key} ({folder}, frame {t}): AbsRel {err_a:.4f} -> {err_b:.4f}  saved {path}", flush=True)
    if log:
        E.write_csv("results/failure_cases.csv", log)
        print("Wrote results/failure_cases.csv")


if __name__ == "__main__":
    main()
