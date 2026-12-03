#!/usr/bin/env python3
"""grade_v6 — объединённый движок: база grade5 + серийная нормализация и тени.

Порядок:
  1. WB по светлым нейтралям (гейны с ограничением) — как в grade5
  2. Плечо в линейном свете (страховка от клиппинга) — как в grade5
  3. Lab: нормализация тёплых поверхностей к цели серии (с весом по b*)
  4. Lab: окна — только цветность, L не трогаем
  5. Lab: подъём теней с сохранением хромы
  6. Мягкий контраст + страховка контраста (не ниже исходного)
  7. Bloom ламп (опционально)

Метрики до/после пишутся в JSON: L, контраст p10-p90, тени %, b* тёплых, b* окон.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from PIL import Image, ImageFilter, ImageOps

CFG = dict(
    # WB (как grade5)
    wb_strength=0.80, wb_clamp=(0.86, 1.16), wb_sat=0.22, wb_pct=88,
    # плечо
    knee=0.78, global_pull=0.28,
    # окна
    window_pull=0.18, window_lo=0.84, window_hi=0.99, window_sat=0.55,
    window_lab_b=-3.0, window_lab_a=-4.0, window_desat=0.35,
    # тёплые поверхности
    warm_a=8.0, warm_b=18.0, warm_target=24.0, warm_pull=0.45,
    # тени
    shadow_L=34.0, shadow_k=0.5, shadow_target=35.0, shadow_chroma=1.10,
    # контраст
    contrast=0.12, contrast_guard=True,
    analyze=900,
)


def lum(a):
    return a[..., 0] * .299 + a[..., 1] * .587 + a[..., 2] * .114


def srgb_to_lin(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def estimate(a_small, cfg):
    y = lum(a_small)
    mx, mn = a_small.max(2), a_small.min(2)
    sat = np.where(mx > 1e-5, (mx - mn) / np.maximum(mx, 1e-5), 0)
    thr = np.percentile(y, cfg["wb_pct"])
    m = (y >= thr) & (sat < cfg["wb_sat"]) & (y > 0.25)
    if m.sum() >= 200:
        means = np.array([a_small[..., c][m].mean() for c in range(3)], np.float32)
        tgt = means.mean()
        gains = np.clip((tgt / np.maximum(means, 1e-3)) ** cfg["wb_strength"], *cfg["wb_clamp"])
    else:
        gains = np.ones(3, np.float32)
    t = np.clip((y - cfg["window_lo"]) / (cfg["window_hi"] - cfg["window_lo"]), 0, 1)
    w = (t ** 1.3) * np.clip((cfg["window_sat"] - sat) / cfg["window_sat"], 0, 1)
    return gains, w


def to_lab(a):
    import cv2
    lab = cv2.cvtColor((a * 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    return lab[..., 0] * 100 / 255, lab[..., 1] - 128, lab[..., 2] - 128


def from_lab(L, A, B):
    import cv2
    lab = np.dstack([np.clip(L * 255 / 100, 0, 255), np.clip(A + 128, 0, 255), np.clip(B + 128, 0, 255)]).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0


def metrics(rgb):
    L, A, B = to_lab(rgb)
    p10, p90 = np.percentile(L, [10, 90])
    warm = (L > 40) & (L < 80) & (A > 5)
    win = (L > 72) & (np.hypot(A, B) < 12)
    return dict(
        L=float(np.median(L)), contrast=float(p90 - p10),
        shadows=float((L < 25).mean() * 100),
        warm_b=float(np.median(B[warm])) if warm.sum() > 500 else None,
        win_b=float(np.median(B[win])) if win.sum() > 500 else None,
        chroma_shadow=float(np.median(np.hypot(A, B)[L < 25])) if (L < 25).sum() > 500 else None,
    )


def grade(img, cfg=CFG):
    full = img.convert("RGB")
    W, H = full.size
    s = cfg["analyze"] / max(W, H)
    small = full.resize((max(1, int(W * s)), max(1, int(H * s))), Image.BILINEAR)
    gains, w_small = estimate(np.asarray(small, np.float32) / 255.0, cfg)

    a = np.asarray(full, np.float32) / 255.0
    m_before = metrics(a)

    # 1. WB
    a = np.clip(a * gains, 0, 1)

    # 2. плечо
    lin = srgb_to_lin(a)
    yl = lin[..., 0] * .2126 + lin[..., 1] * .7152 + lin[..., 2] * .0722
    k = cfg["knee"]; hi = 1 - k
    over = np.clip((yl - k) / hi, 0, 1)
    comp = k + hi * (over / (1 + cfg["global_pull"] * over)) / (1 / (1 + cfg["global_pull"]))
    yl2 = np.where(yl <= k, yl, comp)
    lin = np.clip(lin * np.where(yl > 1e-6, yl2 / np.maximum(yl, 1e-6), 1.0)[..., None], 0, 1)
    a = lin_to_srgb(lin)

    # 3-5. Lab-правки
    L, A, B = to_lab(a)
    Am = A.copy()
    # 3. тёплые поверхности к цели серии, вес по b*
    warm = (A > cfg["warm_a"]) & (B > cfg["warm_b"])
    if warm.sum() > 500:
        cur = float(np.median(B[warm]))
        delta = cur - cfg["warm_target"]
        if delta > 0:
            # тянем хрому, а не только b*: иначе дерево уходит в зелёный (a падает, b тоже)
            w = np.clip((B - cfg["warm_b"]) / 20.0, 0, 1) * warm
            f = 1.0 - cfg["warm_pull"] * (delta / max(cur, 1e-3)) * w
            f = np.clip(f, 0.72, 1.0)
            A = A * f
            B = B * f
    # страховка: красный не должен проседать — иначе сруб зеленеет
    wm = (A > cfg["warm_a"]) & (B > cfg["warm_b"])
    if wm.sum() > 500:
        a_now = float(np.median(A[wm])); a_want = float(np.median(Am[warm])) if warm.sum() > 500 else a_now
        if a_want > a_now:
            A = np.where(wm, A * min(1.15, a_want / max(a_now, 1e-3)), A)
    # 4. окна: только цветность
    win = (B < cfg["window_lab_b"]) & (A < cfg["window_lab_a"]) & (L >= 55)
    if win.sum() > 300:
        A = np.where(win, A * (1 - cfg["window_desat"]), A)
        B = np.where(win, B * (1 - cfg["window_desat"]), B)
    a = from_lab(L, A, B)

    # 6. контраст + страховка
    y = lum(a)
    # контраст добавляем только выше теней: иначе он заваливает низ
    guard = np.clip((y - 0.28) / 0.22, 0, 1)
    y2 = np.clip(y + cfg["contrast"] * guard * (y - 0.5) * 4 * y * (1 - y), 0, 1)
    a = np.clip(a * np.where(y > 1e-4, y2 / np.maximum(y, 1e-4), 1.0)[..., None], 0, 1)
    # 5. тени: подъём после контраста, иначе контраст их снова заваливает
    Ls, As, Bs = to_lab(a)
    sh = np.clip((cfg["shadow_L"] - Ls) / cfg["shadow_L"], 0, 1)
    Ls = Ls + cfg["shadow_k"] * sh * (cfg["shadow_target"] - Ls)
    fac = 1 + (cfg["shadow_chroma"] - 1) * sh
    a = from_lab(np.clip(Ls, 0, 100), As * fac, Bs * fac)

    if cfg["contrast_guard"]:
        L2, _, _ = to_lab(a)
        p10, p90 = np.percentile(L2, [10, 90])
        c_now = p90 - p10
        if c_now < m_before["contrast"]:
            need = m_before["contrast"] - c_now
            mid = (p90 + p10) / 2
            L2 = np.clip(mid + (L2 - mid) * (1 + need / max(c_now, 1e-3)), 0, 100)
            _, A2, B2 = to_lab(a)
            a = from_lab(L2, A2, B2)

    # 7. сохранить исходную яркость: цвет и контраст меняем, экспозицию — нет
    L3, A3, B3 = to_lab(a)
    med_now = float(np.median(L3))
    ratio = np.clip(m_before["L"] / max(med_now, 1e-3), 0.90, 1.12)
    a = from_lab(np.clip(L3 * ratio, 0, 100), A3, B3)

    m_after = metrics(a)
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)), m_before, m_after


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--report", default="")
    ap.add_argument("--limit", type=int, default=0)
    x = ap.parse_args()
    os.makedirs(x.dst, exist_ok=True)
    fs = sorted(glob.glob(os.path.join(x.src, "*.[jJ][pP][gG]")) + glob.glob(os.path.join(x.src, "*.[jJ][pP][eE][gG]")))
    if x.limit:
        fs = fs[:x.limit]
    rep = []
    for p in fs:
        img = ImageOps.exif_transpose(Image.open(p))
        out, mb, ma = grade(img)
        dst = os.path.join(x.dst, os.path.basename(p))
        out.save(dst, quality=95, subsampling=0)
        rep.append({"file": os.path.basename(p), "before": mb, "after": ma})
        print(os.path.basename(p), "L %.1f->%.1f contrast %.0f->%.0f warm_b %.1f->%.1f" % (
            mb["L"], ma["L"], mb["contrast"], ma["contrast"],
            mb["warm_b"] or -1, ma["warm_b"] or -1), flush=True)
    if x.report:
        json.dump(rep, open(x.report, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
