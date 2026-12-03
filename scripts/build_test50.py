#!/usr/bin/env python3
"""Assemble the dark test set: 10 trained frames + 40 held-out, originals byte-for-byte."""
import hashlib
import json
import os
import shutil
from PIL import Image

BASE = "/workspace/photo-pipeline/welna"
CTRL = os.path.join(BASE, "ds_dark54", "control")
CLOUD = os.path.join(BASE, "cloud_new")
OUT = os.path.join(BASE, "dark_test50")
HOLD = "/workspace/.tmp/holdout40.json"

TRAINED = ["01_15-51-29.jpg", "04_IMG_7326.jpg", "05_12-30-50.jpg", "07_12-20-39.jpg",
           "08_16-00-07.jpg", "15_IMG_704.jpg", "21_IMG_713.jpg", "31_IMG_717.jpg",
           "49_IMG_5664.jpg", "50_IMG_6363.jpg"]


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    hold = json.load(open(HOLD, encoding="utf-8"))
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    man = {"trained": [], "holdout": []}

    d = os.path.join(OUT, "10_trained")
    os.makedirs(d)
    for i, f in enumerate(TRAINED, 1):
        src = os.path.join(CTRL, f)
        dst = os.path.join(d, f"{i:02d}_{f.split('_', 1)[1]}")
        shutil.copy2(src, dst)
        with Image.open(src) as im:
            w, h = im.size
        man["trained"].append({"n": i, "file": os.path.basename(dst), "source": f,
                               "bytes": os.path.getsize(src), "w": w, "h": h,
                               "md5": md5(src), "md5_copy": md5(dst)})

    d = os.path.join(OUT, "40_holdout")
    os.makedirs(d)
    for i, r in enumerate(hold, 1):
        src = os.path.join(CLOUD, r["path"])
        dst = os.path.join(d, f"{i:02d}_{r['file']}")
        shutil.copy2(src, dst)
        with Image.open(src) as im:
            w, h = im.size
        man["holdout"].append({"n": i, "file": os.path.basename(dst), "source": r["file"],
                               "shoot": r["day"], "shot_at": r["dt"], "bytes": os.path.getsize(src),
                               "w": w, "h": h, "md5": md5(src), "md5_copy": md5(dst),
                               "max_inliers_vs_train": r["max_inliers_vs_train"],
                               "nearest_control": r["nearest_control"]})

    bad = [x for grp in man.values() for x in grp if x["md5"] != x["md5_copy"]]
    man["totals"] = {
        "trained": len(man["trained"]), "holdout": len(man["holdout"]),
        "md5_mismatch": len(bad),
        "mb": round(sum(x["bytes"] for grp in ("trained", "holdout") for x in man[grp]) / 1e6, 1),
        "rule": "holdout proven outside training: SIFT homography inliers < 10 vs all 54 controls",
    }
    json.dump(man, open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(json.dumps(man["totals"], ensure_ascii=False))
    print("holdout max inliers:", max(x["max_inliers_vs_train"] for x in man["holdout"]))


if __name__ == "__main__":
    main()
