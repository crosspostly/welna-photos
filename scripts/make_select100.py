#!/usr/bin/env python3
"""Copy the selected 100 day/living-room frames byte-for-byte and build a manifest."""
import hashlib
import json
import os
import shutil
from PIL import Image

ROOT = "/workspace/photo-pipeline/welna/mizg"
OUT = "/workspace/photo-pipeline/welna/select100"
SEL = "/workspace/.tmp/sel_final.json"
MAP = "/workspace/.tmp/welna_sheet_map.json"

rooms = [
 ('1. Дом-сауна над оврагом','спальня',[4,5,6,20,21,22,23,24]),
 ('1. Дом-сауна над оврагом','кухня-столовая',[7,26,27,28]),
 ('1. Дом-сауна над оврагом','гостиная',[8,30]),
 ('2. стандарт эко с мансардой','спальня A',[240,241,242,243,244,245,246,247,248]),
 ('2. стандарт эко с мансардой','спальня B',[249,250,251,252,253,254,255,256,257,258,259,260,261,262]),
 ('2. стандарт эко с мансардой','спальня C',[273]),
 ('3. стандарт эко','спальня A',[274,275,276,277]),
 ('3. стандарт эко','спальня B',[279,280,281,282,283]),
 ('3. стандарт эко','спальня C',[285,286,287]),
 ('3. стандарт эко','спальня D',[299,300,301,302,303]),
 ('4. Фэмили 2х местный 1_1','гостиная-зона',[305,306,307,308,311]),
 ('4. Фэмили 2х местный 1_1','спальня',[309,310,312,314,315,316,317,318,319,320,321,322]),
 ('4. Фэмили 2х местный 1_1','гостиная',[348,349,350,351,352,353,354]),
 ('4. Фэмили 2х местный 1_1','кухня',[355,356,357,358,359,360,361,362]),
 ('5. Фэмили 2х местный 1_2','спальня',[367,368,369,370,371,372,374,375]),
 ('5. Фэмили 2х местный 1_2','гостиная',[388,389,390,394]),
 ('5. Фэмили 2х местный 1_2','кухня',[391,392,393,395,396,397,398,401,402,403]),
 ('6. Шале студио+','студия A',[422,423,424,425,426,427,428]),
 ('6. Шале студио+','студия B',[429,430,431]),
 ('6. Шале студио+','студия C',[439,440,441,442,443,444,445,446,447,448,449]),
 ('6. Шале студио+','студия D',[451,452,453,454,455,456,457,458,459,460,461,462,463,464]),
 ('7. Шале сьют с мансардой','гостиная',[478,479,480,481,482,483,484,485,499,500,501,502]),
 ('7. Шале сьют с мансардой','спальня A',[486,487,488,489,490,491,492,493,494,495,496,497,498]),
 ('7. Шале сьют с мансардой','спальня B',[503,504,517,518]),
 ('18. Коттедж семейный 5-ти местный','спальня 1',[49,50,51,52,53,54,55,56,57,58,59]),
 ('18. Коттедж семейный 5-ти местный','кухня-столовая',[60,61,62,63,64,65,66,67,68,69,70,72,73,74,75,76,77,82,83,84,85,86,88,89,90,91,92,93,95,99,100,103,104,105,106,108,109,110,111]),
 ('18. Коттедж семейный 5-ти местный','гостиная',[71,78,79,80,81,87,96,97,98,101,102,112,113,114,115,116,119,120,121,122,123,124,125,126,127]),
 ('18. Коттедж семейный 5-ти местный','гостиная 2',[198,199,200,201,202,203]),
 ('18. Коттедж семейный 5-ти местный','спальня 2',[139,140,141,142,143,144,145,146]),
 ('18. Коттедж семейный 5-ти местный','спальня 3',[152,153,159,160,161,162,163,164,165,166,167,168]),
 ('18. Коттедж семейный 5-ти местный','спальня 4',[184,185,186,187,188,189,190,191,192,193,194,195,196,197]),
 ('18. Коттедж семейный 5-ти местный','спальня 5',[204,205,206,207,208,209]),
 ('День 3','гостиная',[523,525]),
 ('День 3','кухня',[524]),
 ('День 3','спальня',[527,528,530,536,538,540,541]),
]

room_of = {}
for folder, name, nums in rooms:
    for n in nums:
        room_of[n] = (folder, name)

rows = {r["num"]: r for r in json.load(open(MAP, encoding="utf-8"))["rows"] if r.get("num")}
sel = json.load(open(SEL))


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


if os.path.isdir(OUT):
    shutil.rmtree(OUT)
os.makedirs(OUT, exist_ok=True)

manifest = []
for n in sel:
    r = rows[n]
    folder, room = room_of[n]
    src = os.path.join(ROOT, r["path"])
    dst_dir = os.path.join(OUT, folder)
    os.makedirs(dst_dir, exist_ok=True)
    dst = os.path.join(dst_dir, r["name"])
    shutil.copy2(src, dst)
    s_md5, d_md5 = md5(src), md5(dst)
    with Image.open(src) as im:
        w, h = im.size
    manifest.append({
        "num": n, "folder": folder, "room": room, "file": r["name"],
        "source_path": r["path"], "dest": os.path.relpath(dst, OUT),
        "bytes": os.path.getsize(src), "w": w, "h": h,
        "md5": s_md5, "md5_copy": d_md5, "md5_match": s_md5 == d_md5,
        "shot_at": r.get("dt"),
    })

json.dump(manifest, open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
bad = [m for m in manifest if not m["md5_match"]]
print("frames", len(manifest), "md5 mismatch", len(bad),
      "total MB", round(sum(m["bytes"] for m in manifest) / 1e6, 1))
from collections import Counter
for f, c in Counter(m["folder"] for m in manifest).items():
    print(f"  {c:>3} {f}")
for f in set(m["folder"] for m in manifest):
    rs = Counter(m["room"] for m in manifest if m["folder"] == f)
    print(f, dict(rs))
