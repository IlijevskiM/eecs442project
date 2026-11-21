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
