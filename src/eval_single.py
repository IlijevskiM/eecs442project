"""Single-view depth evaluation on NYU Depth v2 or KITTI (Eigen split).

Runs one model on every test image of one dataset, one image at a time. Each
prediction is resized to the ground truth's size, lined up with the ground truth
by a per-image least-squares scale and shift, and scored with AbsRel, RMSE and
delta1 (each averaged over images).

Usage (from the repo root, inside a Great Lakes GPU job):
  python src/eval_single.py --dataset nyu --model DA3-LARGE-1.1
  python src/eval_single.py --dataset kitti --model DA3-SMALL --limit 20   # quick test
  python src/eval_single.py --dataset kitti --model DA3-LARGE-1.1 --res native   # DA3 at the image's own size

Models: DA3-SMALL, DA3-BASE, DA3-LARGE-1.1 (Depth Anything 3), DAv2-LARGE (baseline)

Writes:
  results/runs/<dataset>_<model>_v1_s1.csv       one summary row (skipped with --limit)
  results/per_image/<dataset>_<model>.csv        scores for every image
  figures/examples/<dataset>_<model>_<k>.png     the first 3 images: input, prediction, ground truth
"""
import argparse
import csv
import datetime
import os
import subprocess
import time

import numpy as np
from PIL import Image

WORK = os.environ.get("WORK", ".")
NYU_DIR = os.path.join(WORK, "nyu")
KITTI_DIR = os.path.join(WORK, "monodepth2")
MIN_DEPTH = 1e-3
MAX_DEPTH = {"nyu": 10.0, "kitti": 80.0}  # standard caps
MODELS = ["DA3-SMALL", "DA3-BASE", "DA3-LARGE-1.1", "DAv2-LARGE"]


# ----------------------------------------------------------------------------- data
def nyu_samples(limit=None):
    """Yield (name, RGB image HxWx3 uint8, depth HxW in meters) for the 654 NYU test images."""
    import h5py
    import scipy.io

    f = h5py.File(os.path.join(NYU_DIR, "nyu_depth_v2_labeled.mat"), "r")
    test_idx = scipy.io.loadmat(os.path.join(NYU_DIR, "splits.mat"))["testNdxs"].ravel() - 1  # 1-based
    for i in test_idx[:limit]:
        i = int(i)
        img = np.transpose(f["images"][i], (2, 1, 0))  # stored (3, W, H) -> (H, W, 3)
        gt = np.transpose(f["depths"][i], (1, 0)).astype(np.float32)  # stored (W, H) -> (H, W)
        yield f"nyu_{i:04d}", np.ascontiguousarray(img), gt


def kitti_samples(limit=None):
    """Yield (name, RGB image, LiDAR depth in meters, 0 = no reading) for the 697 KITTI test frames."""
    lines = [l for l in open(os.path.join(KITTI_DIR, "splits/eigen/test_files.txt")).read().split("\n") if l.strip()]
    gts = np.load(os.path.join(KITTI_DIR, "splits/eigen/gt_depths.npz"), allow_pickle=True)["data"]
    assert len(lines) == len(gts), f"{len(lines)} test files but {len(gts)} ground truth maps"
    for k, line in enumerate(lines[:limit]):
        folder, idx, side = line.split()
        assert side == "l", "expected left camera (image_02) only"
        path = os.path.join(KITTI_DIR, "kitti_data", folder, "image_02", "data", f"{int(idx):010d}.png")
        img = np.array(Image.open(path).convert("RGB"))
        yield f"kitti_{k:03d}", img, gts[k].astype(np.float32)


def eval_mask(dataset, gt):
    """Pixels that count: valid ground truth inside the standard crop."""
    h, w = gt.shape
    mask = (gt > MIN_DEPTH) & (gt < MAX_DEPTH[dataset])
    crop = np.zeros_like(mask)
    if dataset == "kitti":  # Garg crop, as in monodepth2's evaluation
        crop[int(0.40810811 * h):int(0.99189189 * h), int(0.03594771 * w):int(0.96405229 * w)] = True
    else:  # Eigen crop for NYU (480 x 640)
        crop[45:471, 41:601] = True
    return mask & crop


# ----------------------------------------------------------------------------- models
class DA3:
    space = "depth"  # DA3 predicts (relative) depth

    def __init__(self, name, res="504"):
        from depth_anything_3.api import DepthAnything3

        self.model = DepthAnything3.from_pretrained(f"depth-anything/{name}").to("cuda").eval()
        self.res = res

    def __call__(self, imgs):
        imgs = list(imgs)
        if self.res == "native":  # shortest side kept at the image's own height (rounded to a multiple of 14)
            h = min(imgs[0].shape[:2])
            kw = dict(process_res=int(round(h / 14)) * 14, process_res_method="lower_bound_resize")
        else:  # DA3's default: longest side scaled to 504
            kw = dict(process_res=int(self.res), process_res_method="upper_bound_resize")
        return np.asarray(self.model.inference(imgs, **kw).depth, dtype=np.float32)  # (N, h, w)


class DAv2:
    space = "disparity"  # Depth Anything V2 predicts relative inverse depth

    def __init__(self):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        mid = "depth-anything/Depth-Anything-V2-Large-hf"
        self.proc = AutoImageProcessor.from_pretrained(mid)
        self.model = AutoModelForDepthEstimation.from_pretrained(mid).to("cuda").eval()

    def __call__(self, imgs):
        import torch

        inputs = self.proc(images=[Image.fromarray(im) for im in imgs], return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = self.model(**inputs).predicted_depth  # (N, h, w)
        return out.float().cpu().numpy()


def load_model(name, res="504"):
    return DAv2() if name == "DAv2-LARGE" else DA3(name, res)


# ----------------------------------------------------------------------------- scoring
def resize(pred, shape):
    """Bilinear resize of a float map to (H, W)."""
    if pred.shape == shape:
        return pred
    return np.asarray(Image.fromarray(pred.astype(np.float32)).resize((shape[1], shape[0]), Image.BILINEAR))


def align(pred, gt, mask, space, max_depth):
    """Least-squares scale and shift so pred best matches gt on the masked pixels; returns depth."""
    p = pred[mask].astype(np.float64)
    g = gt[mask].astype(np.float64)
    if space == "disparity":
        g = 1.0 / g
    s, t = np.linalg.lstsq(np.stack([p, np.ones_like(p)], 1), g, rcond=None)[0]
    out = s * pred.astype(np.float64) + t
    if space == "disparity":
        out = 1.0 / np.clip(out, 1.0 / max_depth, None)
    return np.clip(out, MIN_DEPTH, max_depth)


def metrics(pred, gt):
    """AbsRel, RMSE (meters) and delta1 on matching 1-D arrays of valid pixels."""
    ratio = np.maximum(gt / pred, pred / gt)
    return {
        "abs_rel": float(np.mean(np.abs(gt - pred) / gt)),
        "rmse": float(np.sqrt(np.mean((gt - pred) ** 2))),
        "delta1": float(np.mean(ratio < 1.25)),
    }


def save_example(path, img, pred, gt, mask, max_depth):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.ndimage import maximum_filter

    shown = np.where(mask, gt, 0.0)
    sparse = mask.mean() < 0.5  # KITTI LiDAR: thicken the points so they are visible (display only)
    if sparse:
        shown = maximum_filter(shown, size=5)
    shown = np.where(shown > 0, shown, np.nan)
    vmax = np.nanpercentile(shown, 98)
    rows, cols = (3, 1) if img.shape[1] > 2 * img.shape[0] else (1, 3)  # stack wide KITTI images
    fig, ax = plt.subplots(rows, cols, figsize=(12, 9) if rows == 3 else (15, 4), constrained_layout=True)
    ax[0].imshow(img); ax[0].set_title("Input")
    im = ax[1].imshow(pred, vmin=0, vmax=vmax, cmap="viridis"); ax[1].set_title("Prediction (aligned to ground truth)")
    ax[2].imshow(shown, vmin=0, vmax=vmax, cmap="viridis")
    ax[2].set_title("Ground truth (LiDAR points, enlarged for display)" if sparse else "Ground truth (scored pixels)")
    for a in ax:
        a.axis("off")
    fig.colorbar(im, ax=list(ax[1:]), shrink=0.8, label="depth (m)")
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def run(dataset, model_name, limit=None, predictor=None, n_examples=3, warmup=3, res="504"):
    max_depth = MAX_DEPTH[dataset]
    model = predictor or load_model(model_name, res)
    samples = nyu_samples(limit) if dataset == "nyu" else kitti_samples(limit)
    try:
        import torch

        cuda = torch.cuda.is_available()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        cuda = False

    tag = model_name if res == "504" or not model_name.startswith("DA3") else f"{model_name}_res-{res}"
    os.makedirs("figures/examples", exist_ok=True)
    rows, times = [], []
    for k, (name, img, gt) in enumerate(samples):
        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        pred = model([img])[0]
        if cuda:
            torch.cuda.synchronize()
        if k >= warmup:
            times.append(time.perf_counter() - t0)

        pred = resize(pred, gt.shape)
        mask = eval_mask(dataset, gt)
        aligned = align(pred, gt, mask, model.space, max_depth)
        m = metrics(aligned[mask], gt[mask])
        rows.append({"image": name, **m, "n_pixels": int(mask.sum())})
        if k < n_examples:
            save_example(f"figures/examples/{dataset}_{tag}_{k}.png", img, aligned, gt, mask, max_depth)
        if (k + 1) % 50 == 0:
            print(f"{k + 1} images done", flush=True)

    summary = {
        "model": model_name,
        "dataset": dataset,
        "num_views": 1,
        "spacing": 1,
        "abs_rel": round(float(np.mean([r["abs_rel"] for r in rows])), 4),
        "rmse": round(float(np.mean([r["rmse"] for r in rows])), 4),
        "delta1": round(float(np.mean([r["delta1"] for r in rows])), 4),
        "ms_per_frame": round(1000 * float(np.mean(times)), 1) if times else "",
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if cuda else "",
        "res": res if model_name.startswith("DA3") else "518 (DAv2 default)",
        "n_images": len(rows),
        "date": datetime.date.today().isoformat(),
        "commit": git_commit(),
    }
    return summary, rows


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["nyu", "kitti"])
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--limit", type=int, default=None, help="only the first N images (quick test; no results row saved)")
    ap.add_argument("--res", default="504", help="DA3 input size: 504 (DA3 default, longest side 504) or native (image's own height)")
    args = ap.parse_args()

    summary, rows = run(args.dataset, args.model, args.limit, res=args.res)
    tag = args.model if args.res == "504" or not args.model.startswith("DA3") else f"{args.model}_res-{args.res}"
    print("\n" + "  ".join(f"{k}={v}" for k, v in summary.items()))
    write_csv(f"results/per_image/{args.dataset}_{tag}.csv", rows)
    if args.limit:
        print("Quick test (--limit): summary not saved to results/runs/.")
    else:
        write_csv(f"results/runs/{args.dataset}_{tag}_v1_s1.csv", [summary])
        print(f"Saved results/runs/{args.dataset}_{tag}_v1_s1.csv")


if __name__ == "__main__":
    main()
