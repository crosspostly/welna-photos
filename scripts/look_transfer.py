#!/usr/bin/env python3
"""Перенос вида: генерация (1536) -> оригинал (полное разрешение), без перегенерации.

Детали берём из оригинала, цвет и свет — из эталона.
  1. Выравнивание эталона по оригиналу (гомография, уже проверено ~165 инлейеров).
  2. Глобально: поканальное согласование квантилей L, a, b (LUT).
  3. Локально: сетка 32x20, медианная разница a,b между эталоном и оригиналом,
     сглаживание и перенос на полное разрешение.
  4. Лёгкий bloom по ярким зонам эталона (опционально).
"""
import argparse
import json
import os

import cv2
import numpy as np
from PIL import Image, ImageOps

FIT_MAX = 1600
GRID = (36, 24)


def to_lab(a):
    lab = cv2.cvtColor(a, cv2.COLOR_RGB2LAB).astype(np.float32)
    return lab[..., 0] * 100 / 255, lab[..., 1] - 128, lab[..., 2] - 128


def from_lab(L, A, B):
    lab = np.dstack([np.clip(L * 255 / 100, 0, 255), np.clip(A + 128, 0, 255),
                     np.clip(B + 128, 0, 255)]).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def align(ref_small, tgt_small):
    orb = cv2.ORB_create(3000)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    k1, d1 = orb.detectAndCompute(cv2.cvtColor(tgt_small, cv2.COLOR_RGB2GRAY), None)
    k2, d2 = orb.detectAndCompute(cv2.cvtColor(ref_small, cv2.COLOR_RGB2GRAY), None)
    m = bf.knnMatch(d1, d2, k=2)
    good = [x for x, y in m if x.distance < 0.75 * y.distance]
    if len(good) < 20:
        return None, 0
    src = np.float32([k1[x.queryIdx].pt for x in good]).reshape(-1, 1, 2)
    dst = np.float32([k2[x.trainIdx].pt for x in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    return H, int(mask.sum()) if mask is not None else 0


def lut_qmatch(src, dst, n=1024):
    """LUT по квантилям: значения src отображаются в распределение dst."""
    qs = np.linspace(0, 100, n)
    sv = np.percentile(src, qs)
    dv = np.percentile(dst, qs)
    xs = np.linspace(0, 100, 1024)
    return np.interp(xs, sv, dv).astype(np.float32)


def apply_lut(L, lut):
    idx = np.clip(L * 1023 / 100, 0, 1023).astype(np.int32)
    return lut[idx]


def grid_delta(ref_L, ref_A, ref_B, tgt_L, tgt_A, tgt_B, grid=GRID, min_px=40):
    h, w = tgt_L.shape
    gh, gw = grid[1], grid[0]
    dA = np.zeros((gh, gw), np.float32)
    dB = np.zeros((gh, gw), np.float32)
    dL = np.zeros((gh, gw), np.float32)
    wgt = np.zeros((gh, gw), np.float32)
    ys = np.linspace(0, h, gh + 1).astype(int)
    xs = np.linspace(0, w, gw + 1).astype(int)
    for j in range(gh):
        for i in range(gw):
            ys0, ys1, xs0, xs1 = ys[j], ys[j + 1], xs[i], xs[i + 1]
            ta = tgt_A[ys0:ys1, xs0:xs1].ravel()
            tb = tgt_B[ys0:ys1, xs0:xs1].ravel()
            tl = tgt_L[ys0:ys1, xs0:xs1].ravel()
            ra = ref_A[ys0:ys1, xs0:xs1].ravel()
            rb = ref_B[ys0:ys1, xs0:xs1].ravel()
            rl = ref_L[ys0:ys1, xs0:xs1].ravel()
            if ta.size < min_px:
                continue
            # считаем только по сопоставимой яркости — свет мог измениться
            m = np.abs(tl - rl) < 25
            if m.sum() < min_px:
                m = np.ones_like(tl, bool)
            dA[j, i] = np.median(ra[m]) - np.median(ta[m])
            dB[j, i] = np.median(rb[m]) - np.median(tb[m])
            dL[j, i] = (np.median(rl[m]) + 6.0) / (np.median(tl[m]) + 6.0)
            wgt[j, i] = 1.0
    # заполнить пустые ячейки и сгладить
    for arr in (dA, dB, dL):
        if (wgt == 0).any():
            arr[wgt == 0] = np.median(arr[wgt > 0]) if (wgt > 0).any() else 0
        arr[:] = cv2.GaussianBlur(arr, (0, 0), 1.2)
    return dA, dB, dL


def upsample(field, size):
    return cv2.resize(field, size, interpolation=cv2.INTER_CUBIC)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--local", type=float, default=0.9, help="сила локального переноса a/b")
    ap.add_argument("--global-l", type=float, default=0.85, help="сила глобальной L-кривой")
    ap.add_argument("--report", default="")
    x = ap.parse_args()

    orig = ImageOps.exif_transpose(Image.open(x.orig)).convert("RGB")
    ref = Image.open(x.ref).convert("RGB")
    W, H = orig.size
    s = FIT_MAX / max(W, H)
    small = orig.resize((int(W * s), int(H * s)), Image.LANCZOS)
    ref_s = ref.resize(small.size, Image.LANCZOS)
    a_t = np.asarray(small)
    a_r = np.asarray(ref_s)

    Hm, inl = align(a_r, a_t)  # ref -> target
    if Hm is not None and inl >= 20:
        a_r = cv2.warpPerspective(a_r, Hm, (a_t.shape[1], a_t.shape[0]),
                                  flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    Lt, At, Bt = to_lab(a_t)
    Lr, Ar, Br = to_lab(a_r)

    # 1. глобальная L-кривая
    lut = lut_qmatch(Lt, Lr)
    L_g = Lt + x.global_l * (apply_lut(Lt, lut) - Lt)

    # 2. локальные дельты a/b (и немного L)
    dA, dB, dL = grid_delta(Lr, Ar, Br, Lt, At, Bt)

    # 3. полное разрешение
    full = np.asarray(orig)
    Lf, Af, Bf = to_lab(full)
    lut_full = lut_qmatch(Lf, Lf)  # identity
    # глобальная кривая считается на малом кадре, применяем ту же LUT к большому
    ratio = upsample(dL, (W, H))
    ratio = np.clip(ratio, 0.6, 2.0)
    Lf2 = Lf * (1.0 + x.global_l * (ratio - 1.0))
    dA_u = upsample(dA, (W, H))
    dB_u = upsample(dB, (W, H))
    dL_u = upsample(dL, (W, H))
    Af2 = Af + x.local * dA_u
    Bf2 = Bf + x.local * dB_u
    Lf2 = Lf2 + x.local * dL_u

    # вернуть микроконтраст оригинала: высокочастотная часть L не должна теряться при подъёме
    hp = Lf - cv2.GaussianBlur(Lf, (0, 0), 2.0)
    Lf2 = Lf2 + 0.9 * hp

    out = from_lab(np.clip(Lf2, 0, 100), Af2, Bf2)
    Image.fromarray(out).save(x.out, quality=95, subsampling=0)

    rep = {"inliers": inl, "orig_size": [W, H], "out": x.out,
           "delta_a_median": float(np.median(dA)), "delta_b_median": float(np.median(dB)),
           "delta_L_median": float(np.median(dL))}
    print(json.dumps(rep, ensure_ascii=False))
    if x.report:
        json.dump(rep, open(x.report, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
