#!/usr/bin/env python3
"""Real-ESRGAN general x4v3 (ONNX, dynamic shape) on CPU with tiling.

Output scale 2 or 4 from the 4x model; tiles of 256 px with 16 px overlap.
"""
import argparse
import glob
import os
import time

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

MODEL = "/workspace/.tmp/models/esrgan_general_x4v3.onnx"


def session():
    so = ort.SessionOptions()
    so.intra_op_num_threads = max(8, (os.cpu_count() or 8) - 8)
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(MODEL, sess_options=so, providers=["CPUExecutionProvider"])


def tiled(sess, bgr, tile=256, pad=16):
    h, w = bgr.shape[:2]
    out = np.zeros((h * 4, w * 4, 3), np.float32)
    wsum = np.zeros((h * 4, w * 4, 1), np.float32)
    name = sess.get_inputs()[0].name
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            y0, y1 = max(0, y - pad), min(h, y + tile + pad)
            x0, x1 = max(0, x - pad), min(w, x + tile + pad)
            patch = bgr[y0:y1, x0:x1][:, :, ::-1].astype(np.float32) / 255.0
            t = patch.transpose(2, 0, 1)[None]
            o = sess.run(None, {name: t})[0][0].transpose(1, 2, 0)
            oy, ox = y0 * 4, x0 * 4
            out[oy:oy + o.shape[0], ox:ox + o.shape[1]] += o
            wsum[oy:oy + o.shape[0], ox:ox + o.shape[1]] += 1.0
    img = np.clip(out / np.maximum(wsum, 1e-6), 0, 1)
    return (img[:, :, ::-1] * 255.0 + 0.5).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--tile", type=int, default=256)
    a = ap.parse_args()
    os.makedirs(a.dst, exist_ok=True)
    sess = session()
    files = sorted(glob.glob(os.path.join(a.src, "**", "*.png"), recursive=True))
    print("images:", len(files), flush=True)
    for p in files:
        t0 = time.time()
        bgr = cv2.imread(p, cv2.IMREAD_COLOR)
        big = tiled(sess, bgr, tile=a.tile)
        if a.scale < 4:
            k = 4 // a.scale
            big = cv2.resize(big, (big.shape[1] // k, big.shape[0] // k), interpolation=cv2.INTER_AREA)
        stem = os.path.splitext(os.path.basename(p))[0]
        dst = os.path.join(a.dst, f"{stem}__x{a.scale}.png")
        cv2.imwrite(dst, big, [cv2.IMWRITE_PNG_COMPRESSION, 6])
        print(f"{stem}: {bgr.shape[1]}x{bgr.shape[0]} -> {big.shape[1]}x{big.shape[0]} "
              f"{time.time()-t0:.1f}s {os.path.getsize(dst)//1024//1024} MB", flush=True)


if __name__ == "__main__":
    main()
