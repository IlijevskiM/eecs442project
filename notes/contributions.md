# Contributions

| Date | Who | What |
| 2026-11-20 | Melanija | Got DA3-Large-1.1 running in Colab on 1 and 2 images |

| 2026-11-20 | Melanija | Got DA3-Large-1.1 running in Colab on 1 and 2 images; made single vs. two-view comparison figure |
| 2026-11-21 | Melanija | Set up Great Lakes; downloaded KITTI Eigen test subset (697 frames, 6,703 images, 6.5 GB); built KITTI ground truth |
| 2026-11-21 | Melanija | Set up Great Lakes GPU jobs (V100, PyTorch cu126 build); wrote and tested single-view scoring; ran single-view baselines for 4 models on NYU and KITTI |
| 2026-11-22 | Melanija | Reran DA3 at native input size; compared with the DA3 paper; ran the KITTI views sweep (21 runs, 573 frames); made sweep plots |
| 2026-11-22 | Melanija | Wrote reliability check (bootstrap over drives); ran damaged-frame test (12 runs: blur, dark, JPEG); made damaged-frame chart |
| 2026-11-22 | Melanija | Wrote failure-case script; rendered 9 success/failure cases (clean and JPEG) with per-point error-change maps |
