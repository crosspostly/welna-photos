#!/usr/bin/env python3
"""Объективные метрики кадров для будущей цветокоррекции.

Считает по каждому кадру (превью 800px по длинной стороне):
  - средние/медианные L*, a*, b* в CIELAB (весь кадр);
  - долю пикселей "окна" (L>72 и hypot(a,b)<12);
  - медианный b* внутри маски окна ("голубизна": <0 = голубое, >0 = тёплое);
  - медиану L* в тенях (L<25) и их долю;
  - "жёлтость тёплых поверхностей": медианный b* при L 40-80 и a>5;
  - гистограмму L по 16 бинам.

Корректный цвет:
  * ICC -> sRGB (Display P3 на iPhone иначе даёт сдвиг L*a*b*).
  * Orientation (EXIF 274) применяется до поворота.
  * Кадр без ICC трактуется как sRGB.

Выход: /workspace/.tmp/grade_metrics.json + консольный отчёт со сводкой
по корпусам (interquartile range медиан = метрика единства серии).

Запуск: python3 grade_analyze.py [--root DIR] [--out FILE] [--preview N] [--jobs N]
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageOps

# ---------------------------------------------------------------- константы
ROOT_DEFAULT = "/workspace/photo-pipeline/welna/mizg"
OUT_DEFAULT = "/workspace/.tmp/grade_metrics.json"
PREVIEW_DEFAULT = 800
N_BINS = 16
L_WIN = 72.0     # порог яркости "окна"
C_WIN = 12.0     # порог насыщенности (chroma) "окна"
L_SHADOW = 25.0  # верхняя граница теней
WARM_L = (40.0, 80.0)  # диапазон L для "тёплых поверхностей"
WARM_A = 5.0     # a>WARM_A => тёплый/красноватый

# --------------------------------------------------------- sRGB матрица
# XYZ (D65) -> линейный sRGB
XYZ2RGB = np.array([
    [3.2404542, -1.5371385, -0.4985314],
    [-0.9692660, 1.8760108, 0.0415560],
    [0.0556434, -0.2040259, 1.0572252],
], dtype=np.float64)
SRGB2XYZ = np.linalg.inv(XYZ2RGB)
# Белая точка D65 для Lab
XN, YN, ZN = 0.95047, 1.0, 1.08883


# ----------------------------------------------------------------- sRGB проф.
def _srgb_profile():
    return ImageCms.createProfile("sRGB")


_SRGB = _srgb_profile()


_FULL_LUT: np.ndarray | None = None  # лениво строится в worker'ом


def _icc_full_lut(icc_bytes: bytes) -> np.ndarray | None:
    """Полный LUT 256^3 -> sRGB, точный как ICC (bit-exact), формат (256^3,3)."""
    global _FULL_LUT
    if _FULL_LUT is not None:
        return _FULL_LUT
    try:
        src = ImageCms.ImageCmsProfile(io.BytesIO(icc_bytes))
        transform = ImageCms.buildTransform(
            src, _SRGB, "RGB", "RGB", renderingIntent=0
        )
        ImageCms.getProfileDescription(src)  # проверка валидности
        N = 256
        R, G, B = np.meshgrid(
            np.arange(N, dtype=np.uint8),
            np.arange(N, dtype=np.uint8),
            np.arange(N, dtype=np.uint8),
            indexing="ij",
        )
        big = np.stack([R, G, B], axis=-1).reshape(-1, 3)
        img = Image.fromarray(big.reshape(N * N, N, 3), "RGB")
        _FULL_LUT = np.asarray(
            ImageCms.applyTransform(img, transform), dtype=np.uint8
        ).reshape(-1, 3)
        return _FULL_LUT
    except Exception:
        return None


def _apply_lut(arr_rgb: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """arr_rgb: HxWx3 uint8 в исходном профиле -> uint8 sRGB по полному LUT."""
    a = arr_rgb
    idx = (
        (a[..., 0].astype(np.int32) << 16)
        | (a[..., 1].astype(np.int32) << 8)
        | a[..., 2].astype(np.int32)
    )
    return lut[idx.ravel()].reshape(a.shape)


# ------------------------------------------------------------ Lab-перевод
def _srgb_to_linear(v: np.ndarray) -> np.ndarray:
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def _lab_f(t: np.ndarray) -> np.ndarray:
    d = 6.0 / 29.0
    return np.where(t > d ** 3, np.cbrt(t), t / (3 * d * d) + 4.0 / 29.0)


def rgb_to_lab(arr_rgb: np.ndarray) -> np.ndarray:
    """uint8 HxWx3 sRGB -> float32 HxWx3 CIELAB (D65, L 0..100)."""
    rgb = arr_rgb.astype(np.float64) / 255.0
    lin = _srgb_to_linear(rgb)
    xyz = lin @ SRGB2XYZ.T  # HxWx3
    x = _lab_f(xyz[..., 0] / XN)
    y = _lab_f(xyz[..., 1] / YN)
    z = _lab_f(xyz[..., 2] / ZN)
    L = 116.0 * y - 16.0
    a = 500.0 * (x - y)
    b = 200.0 * (y - z)
    return np.stack([L, a, b], axis=-1).astype(np.float32)


# ------------------------------------------------------------ загрузка кадра
def load_preview(path: str, target: int = PREVIEW_DEFAULT):
    """-> (uint8 sRGB HxWx3, meta dict) или (None, meta) при ошибке.

    Использует libjpeg DCT-скейлинг (draft), чтобы декодировать крупный
    JPEG сразу в ~target px — в разы быстрее полного декодирования.
    """
    meta = {"exif_date": None, "icc": None, "raw_size": None, "error": None}
    try:
        im = Image.open(path)
    except Exception as exc:  # noqa: BLE001
        meta["error"] = f"open: {exc}"
        return None, meta

    raw_w, raw_h = im.size
    meta["raw_size"] = [raw_w, raw_h]

    # EXIF (устойчиво к отсутствию)
    ori = 1
    try:
        ex = im.getexif()
        ori = ex.get(274, 1) or 1
        meta["exif_date"] = ex.get(306)
        if not meta["exif_date"]:
            try:
                meta["exif_date"] = ex.get_ifd(0x8769).get(36867)
            except Exception:
                pass
    except Exception:
        ori = 1

    # DCT-скейлинг до ~2x целевого размера (ориентация может поменяться позже)
    try:
        im.draft("RGB", (target * 2, target * 2))
    except Exception:
        pass

    im = im.convert("RGB")
    if ori != 1:
        try:
            im = ImageOps.exif_transpose(im)
        except Exception:
            pass

    # доделать до target по длинной стороне
    w, h = im.size
    scale = min(1.0, target / float(max(w, h)))
    if scale < 1.0:
        im = im.resize(
            (max(1, round(w * scale)), max(1, round(h * scale))), Image.BILINEAR
        )

    arr = np.asarray(im, dtype=np.uint8)

    # ICC -> sRGB (полный точный LUT; кешируется на процесс)
    icc = None
    try:
        icc = im.info.get("icc_profile")
    except Exception:
        icc = None
    if not icc:
        try:
            icc = Image.open(path).info.get("icc_profile")
        except Exception:
            icc = None
    if icc:
        lut = _icc_full_lut(icc)
        if lut is not None:
            arr = _apply_lut(arr, lut)
            meta["icc"] = "converted"
        else:
            meta["icc"] = "icc_unreadable_srgb_assumed"
    else:
        meta["icc"] = "none_srgb_assumed"

    return arr, meta


# ------------------------------------------------------------ метрики
def compute_metrics(lab: np.ndarray) -> dict:
    L = lab[..., 0].ravel()
    a = lab[..., 1].ravel()
    b = lab[..., 2].ravel()
    n = L.size
    hyp = np.hypot(a, b)
    floors = lambda v: float(v)  # noqa: E731

    mean = {"L": floors(L.mean()), "a": floors(a.mean()), "b": floors(b.mean())}
    med = {
        "L": floors(np.median(L)),
        "a": floors(np.median(a)),
        "b": floors(np.median(b)),
    }

    # окно: яркое и малонасыщенное
    win_mask = (L > L_WIN) & (hyp < C_WIN)
    win_frac = float(win_mask.mean()) if n else 0.0
    win_b_med = float(np.median(b[win_mask])) if win_mask.any() else None
    win_L_med = float(np.median(L[win_mask])) if win_mask.any() else None

    # тени
    sh_mask = L < L_SHADOW
    shadow_frac = float(sh_mask.mean()) if n else 0.0
    shadow_L_med = float(np.median(L[sh_mask])) if sh_mask.any() else None

    # жёлтость тёплых поверхностей
    warm_mask = (L >= WARM_L[0]) & (L <= WARM_L[1]) & (a > WARM_A)
    warm_frac = float(warm_mask.mean()) if n else 0.0
    warm_b_med = float(np.median(b[warm_mask])) if warm_mask.any() else None

    # гистограмма L по 16 бинам (доля пикселей в каждом бине, сумма ~1)
    edges = np.linspace(0.0, 100.0, N_BINS + 1)
    hist, _ = np.histogram(L, bins=edges)
    hist = (hist / float(n)).tolist() if n else [0.0] * N_BINS

    return {
        "n_pixels": int(n),
        "mean_Lab": mean,
        "median_Lab": med,
        "window": {
            "frac": win_frac,
            "b_median": win_b_med,
            "L_median": win_L_med,
        },
        "shadows": {"L_threshold": L_SHADOW, "frac": shadow_frac, "L_median": shadow_L_med},
        "warm_surfaces": {
            "L_range": list(WARM_L),
            "a_min": WARM_A,
            "frac": warm_frac,
            "b_median": warm_b_med,
        },
        "L_hist16": hist,
    }


def analyze_one(path: str, target: int = PREVIEW_DEFAULT) -> dict:
    t0 = time.time()
    arr, meta = load_preview(path, target)
    rec = {
        "path": path,
        "folder": os.path.basename(os.path.dirname(path)),
        "file": os.path.basename(path),
        "exif_date": meta.get("exif_date"),
        "raw_size": meta.get("raw_size"),
        "icc": meta.get("icc"),
    }
    if arr is None:
        rec["error"] = meta.get("error")
        rec["elapsed_s"] = round(time.time() - t0, 3)
        return rec
    try:
        lab = rgb_to_lab(arr)
        rec.update(compute_metrics(lab))
        rec["preview_hw"] = [int(arr.shape[0]), int(arr.shape[1])]
    except Exception as exc:  # noqa: BLE001  # устойчивость: один битый кадр не рушит прогон
        rec["error"] = f"compute: {exc}"
    rec["elapsed_s"] = round(time.time() - t0, 3)
    return rec


# ------------------------------------------------------------ агрегаты
def _iqr(vals: list[float]):
    """Квантили + IQR по одному ряду значений."""
    if not vals:
        return None
    a = np.asarray(vals, dtype=float)
    q1, q3 = np.percentile(a, [25, 75])
    return {
        "n": int(a.size),
        "min": float(a.min()),
        "q1": float(q1),
        "median": float(np.median(a)),
        "q3": float(q3),
        "max": float(a.max()),
        "iqr": float(q3 - q1),
        "std": float(a.std(ddof=1)) if a.size > 1 else 0.0,
    }


def _iqr_by_frame(recs: list[dict], *keys):
    """IQR по МЕДИАНАМ КАДРОВ папки (а не по пулу пикселей).

    Ряд = по одному значению на кадр (свой median/pick). Кадры без значения
    (напр. нет маски окна) выпадают; их число видно в n.
    """
    vals = []
    for r in recs:
        cur = r
        for k in keys:
            if not isinstance(cur, dict) or k not in cur:
                cur = None
                break
            cur = cur[k]
        if isinstance(cur, (int, float)):
            vals.append(float(cur))
    return _iqr(vals)


def aggregate(records: list[dict]) -> dict:
    ok = [r for r in records if "error" not in r and "median_Lab" in r]

    def corpus(*keys):
        """IQR по кадрам всего корпуса, одним рядом."""
        return _iqr_by_frame(ok, *keys)

    overall = {
        "n_frames": len(records),
        "n_ok": len(ok),
        "n_err": len(records) - len(ok),
        "median_L": corpus("median_Lab", "L"),
        "median_a": corpus("median_Lab", "a"),
        "median_b": corpus("median_Lab", "b"),
        "window_frac": corpus("window", "frac"),
        "window_b_median": corpus("window", "b_median"),
        "shadow_frac": corpus("shadows", "frac"),
        "shadow_L_median": corpus("shadows", "L_median"),
        "warm_b_median": corpus("warm_surfaces", "b_median"),
        "warm_frac": corpus("warm_surfaces", "frac"),
    }

    # по папкам: IQR по кадрам папки
    by_folder: dict[str, list[dict]] = {}
    for r in ok:
        by_folder.setdefault(r["folder"], []).append(r)
    folders: dict[str, dict] = {}
    for folder, recs in sorted(by_folder.items()):
        folders[folder] = {
            "n": len(recs),
            "median_L": _iqr_by_frame(recs, "median_Lab", "L"),
            "median_a": _iqr_by_frame(recs, "median_Lab", "a"),
            "median_b": _iqr_by_frame(recs, "median_Lab", "b"),
            "window_frac": _iqr_by_frame(recs, "window", "frac"),
            "window_b_median": _iqr_by_frame(recs, "window", "b_median"),
            "warm_b_median": _iqr_by_frame(recs, "warm_surfaces", "b_median"),
            "shadow_frac": _iqr_by_frame(recs, "shadows", "frac"),
        }

    # средняя гистограмма L по корпусу (взвешенно по пикселям)
    hist_sum = np.zeros(N_BINS)
    wsum = 0
    for r in ok:
        h = r.get("L_hist16")
        if h:
            hist_sum += np.asarray(h) * r["n_pixels"]
            wsum += r["n_pixels"]
    corpus_hist = (hist_sum / wsum).round(4).tolist() if wsum else [0.0] * N_BINS

    return {"overall": overall, "folders": folders, "corpus_L_hist16": corpus_hist}


# ------------------------------------------------------------ вывод
def _fmt(v, nd=2):
    if v is None or (isinstance(v, float) and v != v):
        return "  —  "
    return f"{v:+.{nd}f}" if isinstance(v, float) else str(v)


def print_report(agg: dict, records: list[dict], elapsed: float):
    o = agg["overall"]
    print()
    print("=" * 78)
    print(f"КАДРОВ: {o['n_frames']}  ok={o['n_ok']}  err={o['n_err']}  "
          f"время {elapsed:.1f}s")
    print("=" * 78)
    print("\nОБЩИЙ РАЗБРОС (interquartile range = единство серии)")
    print(f"{'метрика':<22}{'min':>8}{'q1':>8}{'med':>8}{'q3':>8}"
          f"{'max':>8}{'IQR':>8}{'std':>7}")
    rows = [
        ("медиана L*", "median_L"),
        ("медиана a*", "median_a"),
        ("медиана b*", "median_b"),
        ("доля окон", "window_frac"),
        ("b* окон", "window_b_median"),
        ("доля теней", "shadow_frac"),
        ("L* теней", "shadow_L_median"),
        ("b* тёплых", "warm_b_median"),
    ]
    for label, key in rows:
        s = o.get(key)
        if not s:
            print(f"{label:<22}   (нет данных)")
            continue
        nd = 3 if "frac" in key else 2
        print(f"{label:<22}{s['min']:>8.{nd}f}{s['q1']:>8.{nd}f}"
              f"{s['median']:>8.{nd}f}{s['q3']:>8.{nd}f}{s['max']:>8.{nd}f}"
              f"{s['iqr']:>8.{nd}f}{s['std']:>7.{nd}f}")

    print("\nПО ПАПКАМ (median ± IQR по кадрам папки)")
    hdr = f"{'папка':<34}{'n':>4}{'L*':>15}{'b*':>16}{'окна%':>9}{'b*окна':>9}"
    print(hdr)
    print("-" * len(hdr))
    folders = agg["folders"]
    for name, f in folders.items():
        L, b = f["median_L"], f["median_b"]
        w, wb = f["window_frac"], f["window_b_median"]
        nm = name if len(name) <= 33 else name[:32] + "…"
        Ls = f"{_fmt(L['median'],1)}±{L['iqr']:.1f}" if L else "—"
        bs = f"{_fmt(b['median'])}±{b['iqr']:.1f}" if b else "—"
        ws = f"{w['median']*100:.1f}" if w else "—"
        wbs = _fmt(wb["median"]) if wb else "—"
        # n оконного b* < n кадров, если в части кадров маска окна пуста
        wbn = wb["n"] if wb else 0
        tag = "" if (wb is None or wbn == f["n"]) else f"/{wbn}"
        print(f"{nm:<34}{f['n']:>4}{Ls:>15}{bs:>16}{ws:>9}{wbs:>7}{tag:>3}")

    # рейтинги
    def rank_high(key):
        items = [
            (name, f[key]["median"])
            for name, f in folders.items()
            if f.get(key) and f[key]["median"] == f[key]["median"]
        ]
        return sorted(items, key=lambda t: t[1], reverse=True)

    def rank_low(key):
        return list(reversed(rank_high(key)))

    def show(title, items, n=3, unit=""):
        print(f"\n{title}")
        for name, v in items[:n]:
            print(f"  {v:+8.2f}{unit}  {name}")

    show("САМЫЕ ЖЁЛТЫЕ (median b* тёплых поверхностей ↑):", rank_high("warm_b_median"))
    show("САМЫЕ ГОЛУБЫЕ ОКНА (median b* окон ↓):", rank_low("window_b_median"))
    show("САМЫЕ ТЁМНЫЕ (median L* ↓):", rank_low("median_L"))
    show("БОЛЬШЕ ВСЕГО ОКОН (доля ↑):", rank_high("window_frac"))
    print("  (b* окон: <0 = заметно голубое небо; ~0..+8 = окно малонасыщенно/"
          "маска захватила и светлые тёплые поверхности; в кадрах без маски окна "
          "значение считается как nan и выпадает из IQR — см. n/n_окон)")

    # худшие по единству: наибольший IQR b* / L*
    def worst(key, label):
        items = [
            (name, f[key]["iqr"])
            for name, f in folders.items()
            if f.get(key)
        ]
        items.sort(key=lambda t: t[1], reverse=True)
        print(f"\nНАИМЕНЬШЕЕ ЕДИНСТВО — разброс {label} внутри папки (IQR ↑):")
        for name, v in items[:3]:
            print(f"  IQR {v:6.2f}  {name}")

    worst("median_b", "b*")
    worst("median_L", "L*")

    print("\nГИСТОГРАММА L* корпуса (16 бинов, % пикселей):")
    h = agg["corpus_L_hist16"]
    for i, v in enumerate(h):
        lo, hi = i * 100 / N_BINS, (i + 1) * 100 / N_BINS
        bar = "█" * int(round(v * 200))
        print(f"  {lo:5.1f}-{hi:5.1f}: {v*100:6.2f}% {bar}")


# ------------------------------------------------------------ main
def collect_files(root: str) -> list[str]:
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for f in sorted(filenames):
            if f.lower().endswith((".jpeg", ".jpg")):
                out.append(os.path.join(dirpath, f))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT_DEFAULT)
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--preview", type=int, default=PREVIEW_DEFAULT)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--limit", type=int, default=0, help="для теста: 0 = все")
    ap.add_argument("--from-json", default="", help="только переагрегировать существующий JSON")
    args = ap.parse_args()

    preview = args.preview

    if args.from_json:
        with open(args.from_json, encoding="utf-8") as fh:
            prev = json.load(fh)
        recs = prev["frames"]
        agg = aggregate(recs)
        print_report(agg, recs, prev.get("meta", {}).get("elapsed_s", 0.0) or 0.0)
        if args.out:
            prev["overall"] = agg["overall"]
            prev["folders"] = agg["folders"]
            prev["corpus_L_hist16"] = agg["corpus_L_hist16"]
            with open(args.out, "w", encoding="utf-8") as fh:
                json.dump(prev, fh, ensure_ascii=False, indent=1)
            print(f"\nJSON: {args.out}")
        return 0

    if not os.path.isdir(args.root):
        print(f"нет каталога: {args.root}", file=sys.stderr)
        return 2

    files = collect_files(args.root)
    if args.limit:
        files = files[: args.limit]
    if not files:
        print(f"не найдено jpeg в {args.root}", file=sys.stderr)
        return 2
    print(f"найдено файлов: {len(files)}; preview={preview}px; jobs={args.jobs}",
          flush=True)

    t0 = time.time()
    records: list[dict] = []
    jobs = max(1, min(args.jobs, len(files)))
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        futs = {ex.submit(analyze_one, p, preview): p for p in files}
        done = 0
        for fut in as_completed(futs):
            records.append(fut.result())
            done += 1
            if done % 50 == 0 or done == len(files):
                print(f"  обработано {done}/{len(files)}  "
                      f"({time.time()-t0:.1f}s)", flush=True)

    records.sort(key=lambda r: (r["folder"], r["file"]))
    agg = aggregate(records)
    payload = {
        "meta": {
            "root": args.root,
            "preview_px": preview,
            "n_bins_L": N_BINS,
            "thresholds": {
                "window_L_gt": L_WIN, "window_chroma_lt": C_WIN,
                "shadow_L_lt": L_SHADOW,
                "warm_L_range": list(WARM_L), "warm_a_gt": WARM_A,
            },
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "elapsed_s": round(time.time() - t0, 1),
        },
        "overall": agg["overall"],
        "folders": agg["folders"],
        "corpus_L_hist16": agg["corpus_L_hist16"],
        "frames": records,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)

    print_report(agg, records, time.time() - t0)
    print(f"\nJSON: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
