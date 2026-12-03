#!/usr/bin/env python3
"""Cluster near-duplicate frames by dHash and build numbered contact sheets."""
import json, os, sys, math
from collections import defaultdict
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = "/workspace/photo-pipeline/welna/mizg"
SCAN = "/workspace/.tmp/welna_scan.json"
SHEET_DIR = "/workspace/.tmp/welna_sheets"
MAP_OUT = "/workspace/.tmp/welna_sheet_map.json"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
THRESH = 8
COLS, ROWS = 5, 6
TW = 300


def ham(a, b):
    return bin(a ^ b).count("1")


def main():
    rows = json.load(open(SCAN, encoding="utf-8"))
    by = defaultdict(list)
    for i, r in enumerate(rows):
        r["idx"] = i
        by[r["folder"]].append(i)

    # union-find within folder
    parent = list(range(len(rows)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for folder, idxs in by.items():
        H = [int(rows[i]["dhash"], 16) for i in idxs]
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                if ham(H[a], H[b]) <= THRESH:
                    union(idxs[a], idxs[b])

    groups = defaultdict(list)
    for i in range(len(rows)):
        groups[find(i)].append(i)

    reps = []
    for g in groups.values():
        best = max(g, key=lambda i: (rows[i].get("sharp", 0), rows[i]["bytes"]))
        dup = [i for i in g if i != best]
        rows[best]["dups"] = [rows[i]["path"] for i in dup]
        reps.append(best)

    reps.sort(key=lambda i: (rows[i]["folder"], rows[i]["name"]))
    for n, i in enumerate(reps, 1):
        rows[i]["num"] = n

    print(f"frames={len(rows)} clusters={len(reps)}")
    per = defaultdict(int)
    for i in reps:
        per[rows[i]["folder"]] += 1
    for f, c in per.items():
        print(f"  {c:>3} {f}")

    os.makedirs(SHEET_DIR, exist_ok=True)
    font = ImageFont.truetype(FONT, 16)
    small = ImageFont.truetype(FONT, 13)
    per_sheet = COLS * ROWS
    sheets = []
    for s in range(0, len(reps), per_sheet):
        chunk = reps[s:s + per_sheet]
        cells = []
        th = int(TW * 9 / 16)
        for i in chunk:
            r = rows[i]
            im = Image.open(os.path.join(ROOT, r["path"]))
            im.draft("RGB", (TW * 2, TW * 2))
            im = ImageOps.exif_transpose(im)
            im.thumbnail((TW, th * 2), Image.LANCZOS)
            cells.append((r, im))
        cellh = th + 36
        W = COLS * (TW + 8) + 8
        H = ROWS * cellh + 30
        sheet = Image.new("RGB", (W, H), (24, 24, 24))
        d = ImageDraw.Draw(sheet)
        d.text((8, 6), f"sheet {s // per_sheet + 1}  (frames {rows[chunk[0]]['num']}-{rows[chunk[-1]]['num']})", font=font, fill=(255, 255, 255))
        for k, (r, im) in enumerate(cells):
            cx = 8 + (k % COLS) * (TW + 8)
            cy = 30 + (k // COLS) * cellh
            # fit into TW x th box
            im2 = im.copy()
            im2.thumbnail((TW, th), Image.LANCZOS)
            sheet.paste(im2, (cx + (TW - im2.size[0]) // 2, cy))
            d.rectangle([cx, cy, cx + TW - 1, cy + th], outline=(70, 70, 70))
            d.text((cx + 4, cy + th + 2), f"#{r['num']}", font=font, fill=(255, 220, 80))
            d.text((cx + 44, cy + th + 4), f"{r['name']}  {r['w']}x{r['h']}", font=small, fill=(180, 180, 180))
        out = os.path.join(SHEET_DIR, f"sheet_{s // per_sheet + 1:02d}.jpg")
        sheet.save(out, quality=88)
        sheets.append(out)

    for i in reps:
        r = rows[i]
        r["sheet"] = sheets.index([s for s in sheets if True][0]) if False else None
    json.dump({"rows": rows, "reps": reps, "sheets": sheets}, open(MAP_OUT, "w", encoding="utf-8"),
              ensure_ascii=False)
    print("sheets:", len(sheets))
    for s in sheets:
        print(" ", s)


if __name__ == "__main__":
    main()
