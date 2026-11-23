# Evaluation decisions


## Models
- Checkpoints: DA3-SMALL, DA3-BASE, DA3-LARGE-1.1 (the DA3 repo recommends 1.1 for Large because the original had a training bug). Baseline: Depth Anything V2 Large.

## KITTI
- Eigen test split, 697 test frames, stored at $WORK/monodepth2/kitti_data.
- Downloaded only what we use (src/download_kitti_subset.py): left color camera (image_02) for each test frame t and its earlier frames (t-1 to t-7, and t-5, t-10, ..., t-35), LiDAR for each t, and calibration files. 6,703 images, 6.5 GB. Reason: full drives exceeded our 75 GB account limit.
- Extra views are frames before the test frame, since a live robot only has past frames.
- Ground truth: $WORK/monodepth2/splits/eigen/gt_depths.npz from monodepth2's export_gt_depth.py. Saved as an object array because image sizes differ by recording date, so load with allow_pickle=True. Check: 697 maps, first is 375 x 1242, farthest point 78.4 m.
- Depth cap: 80 m (standard for KITTI).

## NYU
- Depth cap: 10 m (standard). Test set: 654 images.
- GPU for all runs and timing: Tesla V100-PCIE-16GB
- GPU for all runs and timing: Tesla V100-PCIE-16GB (Great Lakes gpu partition).
- PyTorch 2.14.1+cu126 (newest build with V100 support). xformers removed: DA3 only uses it for the Giant model, which we don't use.
- 2026-11-22: DA3 at native input size (shortest side = image height: 378 px for KITTI, 476 for NYU) improved every DA3 result vs. the default (longest side 504, which shrinks KITTI to about 154 px tall). KITTI gains most (DA3-Small AbsRel 0.159 -> 0.126), at 2.4-4.5x the time. The views sweep uses native size.
- 2026-11-22: Our single-view delta1 is 2-5 points below the DA3 paper's for both DA3 and DAv2, likely due to evaluation setup (raw LiDAR on all 697 KITTI frames vs. cleaned ground truth on 652 in many papers). The sweep compares DA3 with itself under one setup, so this offset doesn't affect its conclusions.
- 2026-11-22: Reliability check (src/compare_settings.py): paired per-frame comparisons on the 573 sweep frames, 95% CI from 5,000 bootstrap resamples of drives (27 drives); a difference counts as reliable when the CI excludes 0.
- 2026-11-22: Damaged-frame test (stretch goal): DA3-Large, spacing 5, 1/2/4/8 frames; only the test frame damaged (Gaussian blur radius 4; brightness x0.25; JPEG quality 5); earlier frames clean.
- 2026-11-22: Reliability check (src/compare_settings.py): paired per-frame comparisons on the 573 sweep frames; 95% CI from 5,000 bootstrap resamples of drives (27 drives); a difference counts as reliable when the CI excludes 0.
