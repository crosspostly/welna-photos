#!/usr/bin/env python3
"""Единая обработка серии «Дом-сауна» (Canon 60D).

Порядок: баланс по нейтралям → дерево без горчицы → окна отдельно →
локальный подъём теней → мягкие света → лёгкий bloom ламп.

Все параметры вынесены в CONFIG, чтобы можно было подгонять по одному.
"""
import argparse
import glob
import os

import cv2
import numpy as np

CFG = dict(
    neutral_sat=12.0,      # порог насыщенности для «нейтральных» поверхностей
    neutral_L=(40, 90),    # где ищем нейтрали
    target_b=2.0,          # тёплый нейтральный (стены/бельё чуть теплее нуля)
    wood_a=10.0,           # маска дерева/тёплых поверхностей
    wood_b=20.0,
    wood_pull=0.35,        # сколько горчицы убрать у дерева
    shadow_L=26.0,         # ниже этого — тени
    shadow_lift=0.55,      # сила подъёма теней
    shadow_target=20.0,    # к чему поднимаем
    win_L=86.0,            # маска окон
    win_sat=18.0,
    win_desat=0.55,        # сколько цвета убрать в окне
    win_lift=0.35,         # подъём яркости окна к 98
    bloom=0.12,            # сила свечения ламп
    bloom_thr=96.0,
)


def to_lab(bgr):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L = lab[..., 0].astype(np.float32) * 100 / 255
    A = lab[..., 1].astype(np.float32) - 128
    B = lab[..., 2].astype(np.float32) - 128
    return L, A, B


def from_lab(L, A, B):
    lab = np.dstack([
        np.clip(L * 255 / 100, 0, 255),
        np.clip(A + 128, 0, 255),
        np.clip(B + 128, 0, 255),
    ]).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def grade(bgr, cfg=CFG):
    L, A, B = to_lab(bgr)
    sat = cv2.magnitude(A, B)

    # 1. нейтрали: бельё, стены, кафель
    neutral = ((sat < cfg["neutral_sat"]) & (L > cfg["neutral_L"][0]) & (L < cfg["neutral_L"][1])).astype(np.float32)
    if neutral.sum() > 500:
        da = float(np.median(A[neutral > 0]))
        db = float(np.median(B[neutral > 0])) - cfg["target_b"]
    else:
        da = db = 0.0
    wood = ((A > cfg["wood_a"]) & (B > cfg["wood_b"])).astype(np.float32)
    # дерево тянем слабее, чтобы не посереть
    w = 1.0 - 0.25 * wood
    A -= da * w
    B -= db * w

    # 2. горчица у дерева
    B -= cfg["wood_pull"] * wood * np.maximum(B - cfg["wood_b"], 0)

    # 3. окна: обесцветить и подтянуть, чтобы не было кислоты
    win = ((L > cfg["win_L"]) & (sat < cfg["win_sat"])).astype(np.float32)
    if win.sum() > 200:
        A *= 1.0 - cfg["win_desat"] * win
        B *= 1.0 - cfg["win_desat"] * win
        L += cfg["win_lift"] * win * (98.0 - L)

    # 4. тени: мягко поднимаем низ
    sh = np.clip((cfg["shadow_L"] - L) / cfg["shadow_L"], 0, 1)
    L += cfg["shadow_lift"] * sh * (cfg["shadow_target"] - L)

    # 5. света: не даём выжигаться
    hi = np.clip((L - 96.0) / 4.0, 0, 1)
    L -= 0.55 * hi * (L - 96.0)

    out = from_lab(np.clip(L, 0, 100), A, B)

    # 6. bloom ламп на уменьшенной копии (быстро и без ореолов)
    if cfg["bloom"] > 0:
        small = cv2.resize(out, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        hot = np.clip((g - cfg["bloom_thr"] * 2.55) / 255, 0, 1)
        if hot.max() > 0:
            glow = cv2.GaussianBlur(hot, (0, 0), 8)
            glow = cv2.resize(glow, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_LINEAR)
            out = np.clip(out.astype(np.float32) + cfg["bloom"] * 255 * glow[..., None], 0, 255).astype(np.uint8)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.dst, exist_ok=True)
    fs = sorted(glob.glob(os.path.join(a.src, "*.[jJ][pP][gG]")) +
                glob.glob(os.path.join(a.src, "*.[jJ][pP][eE][gG]")) +
                glob.glob(os.path.join(a.src, "*.[pP][nN][gG]")))
    if a.limit:
        fs = fs[:a.limit]
    for p in fs:
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        out = grade(img)
        dst = os.path.join(a.dst, os.path.basename(p))
        cv2.imwrite(dst, out, [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(os.path.basename(p), "ok", flush=True)


if __name__ == "__main__":
    main()
