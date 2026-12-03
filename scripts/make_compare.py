#!/usr/bin/env python3
"""Build before/after contact sheets from the Kaggle infer50 output.

Usage: python3 make_compare.py <out_dir_with_pngs> <inputs_dir> <dest_dir>
"""
import json
import os
import sys

from PIL import Image, ImageDraw, ImageFont, ImageOps

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def main():
    out_dir, inp_dir, dest = sys.argv[1:4]
    os.makedirs(dest, exist_ok=True)
    imgs = {}
    for f in os.listdir(out_dir):
        if f.endswith("__qie2511.png"):
            imgs[f.split("__")[0]] = os.path.join(out_dir, f)
    stems = sorted(imgs)
    print("outputs:", len(stems))
    font = ImageFont.truetype(FONT, 20)
    small = ImageFont.truetype(FONT, 15)
    per = 10
    W, H = 420, 300
    sheets = []
    for s in range(0, len(stems), per):
        chunk = stems[s:s + per]
        rows = (len(chunk) + 1) // 2
        sh = Image.new("RGB", (2 * (W + 8) + 8, rows * (H + 34) + 34), (16, 16, 16))
        dr = ImageDraw.Draw(sh)
        dr.text((8, 6), f"Слева тёмный вход, справа результат — {s//per+1}/{(len(stems)+per-1)//per}",
                font=font, fill=(255, 255, 255))
        for k, stem in enumerate(chunk):
            y = 34 + (k // 2) * (H + 34)
            x0 = 8
            src = None
            for e in (".JPG", ".jpeg", ".jpg", ".png"):
                p = os.path.join(inp_dir, stem + e)
                if os.path.exists(p):
                    src = p
                    break
            cells = [(src, f"{stem} вход"), (imgs[stem], f"{stem} результат")]
            for j, (p, label) in enumerate(cells):
                if not p:
                    continue
                im = Image.open(p)
                im.draft("RGB", (1000, 1000))
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((W, H), Image.LANCZOS)
                cx = x0 + j * (W + 8)
                sh.paste(im, (cx + (W - im.size[0]) // 2, y + (H - im.size[1]) // 2))
                dr.rectangle([cx, y, cx + W - 1, y + H], outline=(70, 70, 70))
                dr.text((cx + 4, y + H + 6), label, font=small, fill=(255, 215, 90))
        path = os.path.join(dest, f"cmp_{s // per + 1}.jpg")
        sh.save(path, quality=90)
        sheets.append(path)
    print("\n".join(sheets))


if __name__ == "__main__":
    main()
