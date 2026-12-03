#!/usr/bin/env python3
"""Scan all MiZg frames: EXIF time, dHash, sharpness, brightness. Save JSON."""
import json, os, sys
from PIL import Image, ImageOps

ROOT = "/workspace/photo-pipeline/welna/mizg"
OUT = "/workspace/.tmp/welna_scan.json"
EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def dhash(im, s=8):
    g = im.convert("L").resize((s + 1, s), Image.LANCZOS)
    px = list(g.getdata())
    bits = 0
    for r in range(s):
        for c in range(s):
            bits = (bits << 1) | (px[r * (s + 1) + c] > px[r * (s + 1) + c + 1])
    return bits


def main():
    rows = []
    for dirpath, _, files in os.walk(ROOT):
        rel = os.path.relpath(dirpath, ROOT)
        if rel.startswith("_"):
            continue
        for name in sorted(files):
            if os.path.splitext(name)[1].lower() not in EXTS:
                continue
            p = os.path.join(dirpath, name)
            rec = {"path": os.path.join(rel, name), "folder": rel, "name": name,
                   "bytes": os.path.getsize(p)}
            try:
                im = Image.open(p)
                ex = im.getexif()
                dt = ex.get(36867) or ex.get(306)
                rec["dt"] = str(dt) if dt else None
                im.draft("RGB", (800, 800))
                im = ImageOps.exif_transpose(im)
                rec["w"], rec["h"] = im.size
                rec["dhash"] = f"{dhash(im):016x}"
                g = im.convert("L")
                rec["mean"] = round(sum(g.resize((64, 64)).getdata()) / 4096, 1)
                import cv2, numpy as np
                arr = np.asarray(g.resize((400, int(400 * g.size[1] / g.size[0]))), np.float32)
                rec["sharp"] = round(float(cv2.Laplacian(arr, cv2.CV_32F).var()), 1)
                im.close()
            except Exception as exc:  # noqa: BLE001
                rec["error"] = repr(exc)
            rows.append(rec)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(rows, fh, ensure_ascii=False, indent=1)
    print("scanned", len(rows), "->", OUT)
    bad = [r for r in rows if "error" in r]
    print("errors", len(bad))
    for b in bad[:5]:
        print(" ", b["path"], b["error"])
    # dt range per folder
    from collections import Counter
    per = {}
    for r in rows:
        d = (r.get("dt") or "")[:10]
        per.setdefault(r["folder"], Counter())[d] += 1
    for f, c in per.items():
        print(f, dict(c.most_common(3)))


if __name__ == "__main__":
    main()
