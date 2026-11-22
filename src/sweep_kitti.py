"""Views sweep on KITTI: does giving DA3 earlier video frames improve depth for one frame?

For each KITTI test frame t, DA3 sees t plus N-1 earlier frames from the same drive,
spaced S frames apart (t-S, t-2S, ...). Only frame t's depth is scored, the same way
as eval_single.py (per-image scale-and-shift alignment, Garg crop, 80 m cap).

So every setting is scored on the same images, the sweep uses only test frames that
have all earlier frames needed by the largest setting (t-1..t-7 and t-5..t-35).

Usage (from the repo root, inside a Great Lakes GPU job):
  python src/sweep_kitti.py --model DA3-LARGE-1.1 --views 8 --spacing 5
  python src/sweep_kitti.py --model DA3-LARGE-1.1 --views 8 --spacing 5 --limit 10   # quick test
  python src/sweep_kitti.py --model DA3-SMALL --views 4 --spacing 1 --corrupt blur  # stretch goal

Writes:
  results/runs/kitti-sweep_<model>_v<N>_s<S>_res-<res>[_<corrupt>].csv   one summary row (not with --limit)
  results/per_image/kitti-sweep_<...>.csv                                scores for every frame
"""
import argparse
import io
import os
import sys
import time

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_single as E  # noqa: E402  (shared loading, alignment and scoring)

MAX_N, SPACINGS = 8, (1, 5)
NEAR_FAR_SPLIT = 20.0  # meters: AbsRel is also reported separately for nearer and farther pixels


def frame_path(folder, t):
    return os.path.join(E.KITTI_DIR, "kitti_data", folder, "image_02", "data", f"{t:010d}.png")


def earlier_frames(t, n, spacing):
    """Frame t first, then n-1 earlier frames: t-spacing, t-2*spacing, ..."""
    return [t - spacing * j for j in range(n)]


def sweep_frames():
    """(index into ground truth, drive folder, frame t) for test frames that have every earlier frame needed."""
    lines = [l for l in open(os.path.join(E.KITTI_DIR, "splits/eigen/test_files.txt")).read().split("\n") if l.strip()]
    keep = []
    for k, line in enumerate(lines):
        folder, idx, _side = line.split()
        t = int(idx)
        needed = {f for s in SPACINGS for f in earlier_frames(t, MAX_N, s)}
        if min(needed) >= 0 and all(os.path.exists(frame_path(folder, f)) for f in needed):
            keep.append((k, folder, t))
    return keep, len(lines)


def corrupt(img, kind):
    """Damage only the test frame (stretch goal)."""
    if kind == "blur":
        return np.array(Image.fromarray(img).filter(ImageFilter.GaussianBlur(radius=4)))
    if kind == "dark":
        return (img.astype(np.float32) * 0.25).astype(np.uint8)
    if kind == "jpeg":
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="JPEG", quality=5)
        return np.array(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
    return img


class DA3Sweep:
    """DA3 on a list of views, test frame first and used as the reference view."""

    space = "depth"

    def __init__(self, name, res):
        import torch
        from depth_anything_3.api import DepthAnything3

        if torch.cuda.get_device_capability()[0] < 8:
            # Older GPUs like the V100 have no native bfloat16. DA3 picks bfloat16 whenever PyTorch reports
            # support (newer PyTorch reports emulated support), and attention then falls back to a path that
            # stores the full attention table (23 GB for 8 native-size KITTI views). Forcing float16 lets
            # PyTorch use its memory-efficient attention instead; the math path is switched off so any
            # remaining fallback fails loudly rather than running out of memory.
            torch.cuda.is_bf16_supported = lambda *args, **kwargs: False
            torch.backends.cuda.enable_math_sdp(False)
        self.model = DepthAnything3.from_pretrained(f"depth-anything/{name}").to("cuda").eval()
        self.res = res

    def __call__(self, imgs):
        if self.res == "native":
            kw = dict(process_res=int(round(min(imgs[0].shape[:2]) / 14)) * 14, process_res_method="lower_bound_resize")
        else:
            kw = dict(process_res=int(self.res), process_res_method="upper_bound_resize")
        out = self.model.inference(list(imgs), ref_view_strategy="first", **kw)
        return np.asarray(out.depth, dtype=np.float32)  # (N, h, w); index 0 is the test frame


def run(model_name, n, spacing, res="native", limit=None, corruption=None, predictor=None, warmup=3, n_examples=2):
    frames, total = sweep_frames()
    print(f"Sweep set: {len(frames)} of {total} test frames have all earlier frames needed", flush=True)
    frames = frames[:limit]
    gts = np.load(os.path.join(E.KITTI_DIR, "splits/eigen/gt_depths.npz"), allow_pickle=True)["data"]
    model = predictor or DA3Sweep(model_name, res)
    max_depth = E.MAX_DEPTH["kitti"]
    try:
        import torch

        cuda = torch.cuda.is_available()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        cuda = False

    tag = f"kitti-sweep_{model_name}_v{n}_s{spacing}_res-{res}" + (f"_{corruption}" if corruption else "")
    os.makedirs("figures/examples", exist_ok=True)
    rows, times = [], []
    for i, (k, folder, t) in enumerate(frames):
        imgs = [np.array(Image.open(frame_path(folder, f)).convert("RGB")) for f in earlier_frames(t, n, spacing)]
        if corruption:
            imgs[0] = corrupt(imgs[0], corruption)
        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            pred = model(imgs)[0]
        except Exception as e:
            msg = str(e).lower()
            if "out of memory" in msg:
                raise SystemExit(f"Out of GPU memory with {n} views at res={res}. Try fewer views or --res 504.")
            if "no available kernel" in msg:
                raise SystemExit(f"No memory-efficient attention kernel for this setting on this GPU:\n{e}")
            raise
        if cuda:
            torch.cuda.synchronize()
        if i >= warmup:
            times.append(time.perf_counter() - t0)

        gt = gts[k].astype(np.float32)
        pred = E.resize(pred, gt.shape)
        mask = E.eval_mask("kitti", gt)
        aligned = E.align(pred, gt, mask, model.space, max_depth)
        m = E.metrics(aligned[mask], gt[mask])
        near, far = mask & (gt < NEAR_FAR_SPLIT), mask & (gt >= NEAR_FAR_SPLIT)
        m["abs_rel_near"] = float(np.mean(np.abs(gt[near] - aligned[near]) / gt[near])) if near.any() else np.nan
        m["abs_rel_far"] = float(np.mean(np.abs(gt[far] - aligned[far]) / gt[far])) if far.any() else np.nan
        rows.append({"image": f"kitti_{k:03d}", "drive": folder, "frame": t, **m})
        if i < n_examples:
            E.save_example(f"figures/examples/{tag}_{i}.png", imgs[0], aligned, gt, mask, max_depth)
        if (i + 1) % 50 == 0:
            print(f"{i + 1} frames done", flush=True)

    def avg(key):
        return round(float(np.nanmean([r[key] for r in rows])), 4)

    summary = {
        "model": model_name,
        "dataset": "kitti_sweep",
        "num_views": n,
        "spacing": spacing,
        "res": res,
        "corrupt": corruption or "",
        "abs_rel": avg("abs_rel"),
        "rmse": avg("rmse"),
        "delta1": avg("delta1"),
        "abs_rel_near": avg("abs_rel_near"),
        "abs_rel_far": avg("abs_rel_far"),
        "ms_per_frame": round(1000 * float(np.mean(times)), 1) if times else "",
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if cuda else "",
        "n_images": len(rows),
        "date": E.datetime.date.today().isoformat(),
        "commit": E.git_commit(),
    }
    return tag, summary, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=["DA3-SMALL", "DA3-BASE", "DA3-LARGE-1.1"])
    ap.add_argument("--views", type=int, required=True, choices=[1, 2, 4, 8], help="total frames DA3 sees, including the test frame")
    ap.add_argument("--spacing", type=int, default=1, choices=list(SPACINGS), help="frames between consecutive views")
    ap.add_argument("--res", default="native", help="native (image's own height) or 504 (DA3 default)")
    ap.add_argument("--corrupt", default=None, choices=["blur", "dark", "jpeg"], help="damage the test frame only")
    ap.add_argument("--limit", type=int, default=None, help="only the first N sweep frames (quick test; no results row saved)")
    args = ap.parse_args()

    tag, summary, rows = run(args.model, args.views, args.spacing, args.res, args.limit, args.corrupt)
    print("\n" + "  ".join(f"{k}={v}" for k, v in summary.items()))
    E.write_csv(f"results/per_image/{tag}.csv", rows)
    if args.limit:
        print("Quick test (--limit): summary not saved to results/runs/.")
    else:
        E.write_csv(f"results/runs/{tag}.csv", [summary])
        print(f"Saved results/runs/{tag}.csv")


if __name__ == "__main__":
    main()
