"""Download only the KITTI files this project needs, without downloading full zips.

KITTI raw data comes as one large zip per drive. This script reads each zip
over the network and pulls out only:
  - the left color image (image_02) for every Eigen test frame t and the frames
    used as extra views: t-1..t-7 (spacing 1) and t-5, t-10, ..., t-35 (spacing 5)
  - the LiDAR scan (velodyne_points) for each test frame, to build ground truth
  - the calibration files for each date
Files that already exist are skipped, so it is safe to rerun after an interruption.

Usage:
  python download_kitti_subset.py OUT_DIR EIGEN_TEST_FILES_TXT ARCHIVE_LIST_TXT
Needs: pip install remotezip
"""
import os
import sys
import time

from remotezip import RemoteZip

out_dir, split_file, archive_list = sys.argv[1:4]
OFFSETS = sorted(set(range(8)) | {5 * k for k in range(8)})

need = {}  # "2011_09_26/2011_09_26_drive_0002_sync" -> (image frames, lidar frames)
for line in open(split_file):
    folder, idx, _side = line.split()
    t = int(idx)
    imgs, lidar = need.setdefault(folder, (set(), set()))
    imgs.update(t - o for o in OFFSETS if t - o >= 0)
    lidar.add(t)
dates = {f.split("/")[0] for f in need}
drives = {f.split("/")[1] for f in need}


def wanted(name):
    p = name.split("/")
    if len(p) == 2:  # calibration file, e.g. 2011_09_26/calib_cam_to_cam.txt
        return p[0] in dates and p[1].startswith("calib")
    if len(p) != 5 or p[3] != "data" or not p[4]:
        return False
    folder = p[0] + "/" + p[1]
    if folder not in need:
        return False
    imgs, lidar = need[folder]
    frame = int(p[4].split(".")[0])
    if p[2] == "image_02":
        return frame in imgs
    if p[2] == "velodyne_points":
        return frame in lidar
    return False


urls = []
for url in open(archive_list).read().split():
    zip_name = url.rsplit("/", 1)[-1]
    stem = zip_name[: -len(".zip")]
    if stem in drives or (stem.endswith("_calib") and stem[: -len("_calib")] in dates):
        urls.append(url)
print(f"{len(need)} test drives, {len(dates)} dates -> {len(urls)} zips to read")

os.makedirs(out_dir, exist_ok=True)
for i, url in enumerate(urls, 1):
    name = url.rsplit("/", 1)[-1]
    for attempt in range(3):
        try:
            with RemoteZip(url) as zf:
                members = [m for m in zf.namelist() if wanted(m)]
                todo = [m for m in members if not os.path.exists(os.path.join(out_dir, m))]
                for m in todo:
                    dest = os.path.join(out_dir, m)
                    os.makedirs(os.path.dirname(dest), exist_ok=True)
                    with open(dest + ".part", "wb") as f:  # rename only when complete
                        f.write(zf.read(m))
                    os.replace(dest + ".part", dest)
            print(f"[{i}/{len(urls)}] {name}: {len(members)} needed, {len(todo)} downloaded")
            break
        except Exception as e:  # network hiccup: wait and retry the same zip
            print(f"[{i}/{len(urls)}] {name}: error ({e}), retrying ({attempt + 1}/3)")
            time.sleep(10)
    else:
        print(f"[{i}/{len(urls)}] {name}: FAILED after 3 tries; rerun the script later")

# Summary
missing = []
for folder, (imgs, lidar) in need.items():
    for t in lidar:
        for sub, ext in (("image_02", "png"), ("velodyne_points", "bin")):
            if not os.path.exists(os.path.join(out_dir, folder, sub, "data", f"{t:010d}.{ext}")):
                missing.append(f"{folder}/{sub}/data/{t:010d}.{ext}")
n_img = sum(len(v[0]) for v in need.values())
print(f"Needed: {n_img} images and {sum(len(v[1]) for v in need.values())} LiDAR scans")
print(f"Missing test-frame files: {len(missing)}" + (f" (first: {missing[0]})" if missing else ""))
if missing:
    print("Rerun this script to fetch what's missing.")
