#!/usr/bin/env python3
"""Pick dark holdout frames from cloud_new, proven outside the 54 training pairs.

SIFT + FLANN, homography inliers < 10 vs every control = outside the set.
Quota: 25 frames from shoot 1 (09.11), 15 from shoot 2 (10.11).
Picks must also be distinct from each other (< 25 inliers).
"""
import json
import os
import time
import cv2
import numpy as np
from PIL import Image, ImageOps

BASE = "/workspace/photo-pipeline/welna"
CTRL = os.path.join(BASE, "ds_dark54", "control")
CLOUD = os.path.join(BASE, "cloud_new")
OUT = "/workspace/.tmp/holdout40.json"
LOG = "/workspace/.tmp/holdout40.log"
QUOTA = {"1 й день": 25, "2 й день 10.11": 15}
TARGET = sum(QUOTA.values())

sift = cv2.SIFT_create(700)
FLANN = dict(algorithm=1, trees=4)
flann = cv2.FlannBasedMatcher(FLANN, dict(checks=32))


def feat(p):
    im = Image.open(p)
    im.draft("RGB", (800, 800))
    im = ImageOps.exif_transpose(im).convert("L")
    kp, de = sift.detectAndCompute(np.asarray(im, np.uint8), None)
    return kp, de


def inliers(kp1, d1, kp2, d2, thr=0.75, ransac=4.0):
    if d1 is None or d2 is None or len(kp1) < 20 or len(kp2) < 20:
        return 0
    try:
        m = flann.knnMatch(d1, d2, k=2)
    except cv2.error:
        return 0
    good = [x for x, y in m if x.distance < thr * y.distance]
    if len(good) < 18:
        return 0
    src = np.float32([kp1[x.queryIdx].pt for x in good]).reshape(-1, 1, 2)
    dst = np.float32([kp2[x.trainIdx].pt for x in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac)
    return int(mask.sum()) if mask is not None else 0


def main():
    log = open(LOG, "w", buffering=1)

    def say(*a):
        print(*a, file=log, flush=True)

    ctrls = [f for f in sorted(os.listdir(CTRL)) if f.lower().endswith((".jpg", ".png", ".jpeg"))]
    C = []
    for f in ctrls:
        kp, de = feat(os.path.join(CTRL, f))
        C.append((f, kp, de))
    used = {f.split("_", 1)[1].rsplit(".", 1)[0] for f in ctrls}
    say(f"controls {len(C)}")

    rows = json.load(open("/workspace/.tmp/cloudnew_scan.json", encoding="utf-8"))
    cands = [r for r in rows if r["file"].rsplit(".", 1)[0] not in used]
    # dark only: after sunset (16:40 on 10-12 Nov near Moscow). Day-2 shoot has daytime frames too.
    cands = [r for r in cands if (r["dt"] or " ")[11:16] >= "16:45"]
    t0 = time.time()
    picked = []
    for day, q in QUOTA.items():
        got = 0
        pool = sorted([r for r in cands if r["day"] == day], key=lambda r: r["dt"] or "")
        for r in pool:
            if got >= q:
                break
            kp, de = feat(os.path.join(CLOUD, r["path"]))
            worst, near = 0, None
            for f, k2, d2 in C:
                v = inliers(kp, de, k2, d2)
                if v > worst:
                    worst, near = v, f
            if worst >= 10:
                continue
            dup = 0
            for p in picked:
                dup = max(dup, inliers(kp, de, p["_kp"], p["_de"], thr=0.8, ransac=6.0))
                if dup >= 25:
                    break
            if dup >= 25:
                continue
            picked.append({"file": r["file"], "day": r["day"], "dt": r["dt"], "path": r["path"],
                           "max_inliers_vs_train": worst, "nearest_control": near,
                           "_kp": kp, "_de": de})
            got += 1
            say(f"+ {len(picked):02d}/{TARGET} {day} {r['file']} {r['dt']} inl={worst}")
        say(f"-- day {day}: {got}/{q}")

    clean = [{k: v for k, v in p.items() if not k.startswith("_")} for p in picked]
    json.dump(clean, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    say(f"DONE picked={len(clean)} in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
