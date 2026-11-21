# Problems and fixes

- 2026-11-20: DA3 install failed in Colab. Fixes: DA3's Python limit (<=3.13) blocked Colab's 3.13.x, so we installed requirements.txt directly and added src/ to sys.path; DA3 doesn't list addict as a dependency, so we installed it by hand; Colab's preinstalled OpenCV clashed with DA3's, so we uninstalled opencv-python-headless and opencv-contrib-python.
- 2026-11-21: Unzipping full KITTI drives ran out of space (75 GB account limit). Fix: wrote src/download_kitti_subset.py to pull only the needed frames from KITTI's online zips (6.5 GB total).
- 2026-11-21: monodepth2's export_gt_depth.py (from 2019) failed with current libraries. Fixes: pip install six; replaced np.int with int in kitti_utils.py; saved with dtype=object because KITTI image sizes differ by date.
