# Welna — два рантайма: Kaggle и Rust

Документ-памятка, чтобы пайплайн можно было собрать и на бесплатном Kaggle, и локально на Rust.
Рабочий код — в `scripts/`. Здесь: что уже проверено живым прогоном и что нет.

---

## 1. Разделение слоёв

| Слой | Что это | Kaggle | Rust |
|---|---|---|---|
| Источник данных | облако mail.ru `MiZg/y4yRymHBs` | `scripts/dl_mizg_all.py` | тот же HTTP-протокол, любой клиент |
| Отбор кадров | EXIF + dHash + контактые листы | `scripts/scan_frames.py`, `scripts/build_sheets.py` | `image` + `img_hash` крейты |
| Проверочный набор | «вне обучения» по SIFT-гомографии | `scripts/pick_holdout.py` | `opencv` bindings |
| Обучение | LoRA «тёмное → день» | `kaggle/train.py` | ffai/flame или вызов tch-rs |
| Инференс | Qwen-Image-Edit + LoRA | `kaggle/infer50.py` | — |

Правило: **результат не должен зависеть от рантайма.** Всё, что влияет на картинку, задано
константами в одном месте: seed 23, 4 шага, cfg 1.0, euler/simple, рабочая ширина 1504×1008.

---

## 2. Kaggle: что проверено

### 2.1. Ограничения, которые реально встают поперёк

- GPU: T4 ×2, но **карту берём одну** — 16 ГБ видеопамяти, ≈29 ГБ оперативной.
- Рабочий диск: 20 ГБ. Bf16-веса Qwen-Image-Edit-2511 — 40 ГБ, не влезают.
- Ядро живёт до 9 часов, квота ≈30 ч/неделю.
- Python в образе — 3.13; ai-toolkit на нём падает (scipy, oyaml).

### 2.2. Обучение Qwen 20B на Kaggle — НЕ влезает

Проба 03.12.2026, `daoqub/welna-qie-t4-probe`:

- модель подключена как Kaggle Model, 54 ГБ смонтированы в `/kaggle/input` (на рабочий диск не капает)
- процесс убит с кодом 137 на загрузке шардов 3/5
- причина: bf16 20B = 40 ГБ > 29 ГБ RAM; до GPU дело не дошло
- понизить память нельзя: 4-битные веса всё равно читаются целиком

Вывод: Qwen-Image-Edit (20B) обучать только на машине с ≥64 ГБ RAM. Kaggle — нет.

### 2.3. Что на Kaggle работает

- **4B-модель** (arch `flux2_klein_4b`) — прошлый прогон: 200 шагов, 1 ч 38 мин, **29,5 с/шаг**, без OOM.
  Отсюда бюджет: 300 шагов ≈ 2,5 ч, 600 шагов ≈ 5 ч + установка ⇒ упирается в лимит ядра.
- **Инференс Qwen-Image-Edit** (GGUF Q4_K_M, ComfyUI) — влезает в одну T4.

### 2.4. Грабли, которые уже стоили времени

| Симптом | Причина | Как лечить |
|---|---|---|
| `curl: (3) URL rejected: Malformed input` × 8 ретраев, 2 ч впустую | URL модели пришёл пустым из переменной окружения | URL вписывать константой в код, не в env |
| `rc 137` на загрузке шардов | OOM оперативной памяти, не VRAM | см. 2.2 |
| `ModuleNotFoundError: oyaml` / scipy при pip | Python 3.13 в образе Kaggle | micromamba pytnon 3.11 + torch 2.11 + requirements.txt ai-toolkit |
| все 50 кадров падают `torch.OutOfMemoryError` в KSampler, занято 14,39 из 14,56 ГБ | запуск ComfyUI с `--gpu-only`: слои не выгружаются в RAM, модель + 2 LoRA не влезают в T4 | не ставить `--gpu-only`; дать ComfyUI самому выгружать слои (или `--lowvram`, или 1216×816) |
| `403 Forbidden` на `CreateDatasetVersion` | у токена Kaggle нет права на новую версию | создавать новый датасет (`dataset_create_new`), а не версию |
| `No space left on device` при заливке датасета | пакет пишет временный zip в `/tmp` (512 МБ tmpfs) | `TMPDIR=/workspace/bigtmp` |
| `dir_mode='skip'` → датасет пустой | папки пропускаются | только `dir_mode='zip'` |

### 2.5. Как запускать

```bash
# ключ Kaggle: ~/.kaggle/access_token (Bearer), kaggle.json не нужен
export KAGGLE_API_TOKEN=$(cat ~/.kaggle/access_token)

# 1. датасет с парами (control/ + target/)
cd /path/to/ds_dark54 && TMPDIR=/workspace/bigtmp python3 -m kaggle datasets create -p . --dir-mode zip

# 2. ядро
python3 -m kaggle kernels push -p kaggle/
python3 -m kaggle kernels status daoqub/<slug>

# 3. забрать результат
python3 -m kaggle kernels output daoqub/<slug> -p ./out --force
```

`kernel-metadata.json` — минимальный рабочий вид:

```json
{
  "id": "daoqub/<slug>", "title": "<Slug>", "code_file": "train.py",
  "language": "python", "kernel_type": "script", "is_private": true,
  "enable_gpu": true, "enable_internet": true,
  "dataset_sources": ["daoqub/welna-dark54-v2"],
  "model_sources": ["qwen-lm/qwen-image-edit/transformers/qwen-image-edit-2511/1"],
  "machine_shape": "NvidiaTeslaT4"
}
```

Точный `model_sources` для Qwen: `qwen-lm/qwen-image-edit/transformers/qwen-image-edit-2511/1`
(owner/model/framework/instance/version — все пять частей обязательны).

---

## 3. Rust: как переложить тот же пайплайн

Здесь **ничего ещё не запускалось** — это план, а не отчёт.

### 3.1. Крейты

- HTTP: `reqwest` (blocking) — совместим с протоколом mail.ru из `dl_mizg_all.py`.
- EXIF: `kamadak-exif`.
- Картинки: `image`, `fast_image_resize` (lanczos).
- dHash: `img_hash` (или 30 строк руками — сравнение соседних пикселей 8×8).
- SIFT/гомография: `opencv` — единственный крейт с честным SIFT; `imageproc` этого не умеет.
- JPEG: `image` + `mozjpeg` для сохранения.

### 3.2. Что переписать первым

1. **Загрузчик** — проще всего и снимает главную зависимость от облачного API.
   Ключевое: `dispatcher` запрашивать с той же машины, что качает (URL привязан к IP),
   перезапрашивать при ошибке, размер сверять с `size` из `/api/v4/public/list`.
2. **Скан + дедуп** — чистые функции без ML, переносятся один в один: те же 64-битные хэши.
3. **Отбор «вне обучения»** — только через `opencv` bindings (SIFT + `findHomography` с RANSAC).
   Порог не менять: <10 инлейеров = кадр вне набора.
4. **Инференс** — самое дорогое. Qwen-Image-Edit в Rust нативно не гоняется (нет готовых весов
   в формате tch); вариант — вызывать ComfyUI по HTTP из Rust, а не портировать модель.

### 3.3. Что можно не переносить

- Обучение LoRA — оставить на Python/Kaggle: выигрыша от Rust нет, риск большой.
- Контактные листы — косметика, разовый Python-скрипт дешевле.

---

## 4. Константы, которые нельзя менять при сравнении версий

```
seed = 23
steps = 4          (Lightning-дистилляция)
cfg = 1.0
sampler = euler, scheduler = simple
рабочий размер = 1504×1008 (кратно 16)
порог «вне обучения» = <10 инлейеров SIFT против всех control-кадров
дедуп набора = Хэмминг dHash ≤8 — один кадр
```

Если хоть одна из этих величин отличается между Kaggle и Rust — сравнивать результаты нельзя.

---

## 5. Чего тут нет (честно)

- Rust-версия не написана и не запускалась.
- Обучение на Kaggle 4B не запускалось на реальных 54 парах — только тестовая проба.
- Инференс 50 кадров на Kaggle: первый заход упал (пустой URL), перезапуск в работе.
