"""Welna dark test: Qwen-Image-Edit-2511 GGUF Q4_K_M + Lightning 4-step + our dark54 LoRA.

Self-contained: model URLs are constants. One fixed configuration, one render per input.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

HF = "https://huggingface.co"
COMFY_TAG = "v0.46.3"
GGUF_NODE_COMMIT = "6ea2651e7df66d7585f6ffee804b20e92fb38b8a"
WORK = Path("/kaggle/working")
OUT = WORK / "out"
COMFY = Path("/tmp/ComfyUI")
INPUT = Path("/kaggle/input")
URL = "http://127.0.0.1:8188"
WORK_W, WORK_H = 1504, 1008
STEPS = 4
SEED = 23
# Каждый чекпойнт обучения отдельным прогоном: без сетки «шаги x кадры» не выбрать, какой шаг лучший.
LORA_FILES = tuple(os.environ.get("LORA_FILES", "welnapro_dark54.safetensors").split(","))
LORA_TAG = os.environ.get("LORA_TAG", "")

MODELS = [
    (f"{HF}/unsloth/Qwen-Image-Edit-2511-GGUF/resolve/main/qwen-image-edit-2511-Q4_K_M.gguf",
     "models/unet/qwen-image-edit-2511-Q4_K_M.gguf"),
    (f"{HF}/lightx2v/Qwen-Image-Edit-2511-Lightning/resolve/main/"
     "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors",
     "models/loras/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"),
    (f"{HF}/Comfy-Org/Qwen-Image/resolve/main/split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors",
     "models/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors"),
    (f"{HF}/Comfy-Org/Qwen-Image/resolve/main/split_files/vae/qwen_image_vae.safetensors",
     "models/vae/qwen_image_vae.safetensors"),
]

PROMPT = (
    "welnapro Relight this hotel interior as a professional interior photograph: soft even daylight, "
    "lifted shadows, no dark corners, existing lamps glowing softly warm, natural wood tones without "
    "orange cast, neutral whites, balanced window exposure. Keep the camera, framing, every object, "
    "material, text and the view outside exactly unchanged.")


def sh(cmd):
    print("$", cmd[:250], flush=True)
    subprocess.run(cmd, shell=True, check=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 1e6:
        return
    for attempt in range(6):
        r = subprocess.run(["curl", "-sSL", "--http1.1", "--retry", "8", "--retry-all-errors",
                            "-C", "-", "-o", f"{dst}.part", url], check=False)
        if r.returncode == 0:
            Path(f"{dst}.part").rename(dst)
            return
        print("download retry", attempt, r.returncode, flush=True)
        time.sleep(10)
    raise SystemExit(f"download failed: {url}")


def setup():
    if not COMFY.exists():
        sh(f"git clone -q --depth 1 --branch {COMFY_TAG} https://github.com/Comfy-Org/ComfyUI {COMFY}")
    node = COMFY / "custom_nodes/ComfyUI-GGUF"
    if not node.exists():
        sh(f"git clone -q https://github.com/city96/ComfyUI-GGUF {node} && git -C {node} checkout -q {GGUF_NODE_COMMIT}")
    import re
    keep = []
    for req in (COMFY / "requirements.txt", node / "requirements.txt"):
        for line in Path(req).read_text().splitlines():
            name = re.split(r"[<>=!~\[ ;]", line.strip().lower())[0]
            if line.strip() and not line.startswith("#") and name not in (
                    "torch", "torchvision", "torchaudio", "pillow", "numpy"):
                keep.append(line.strip())
    sh(f"{sys.executable} -m pip install -q " + " ".join(repr(r) for r in keep))
    sizes = {}
    for url, rel in MODELS:
        dst = COMFY / rel
        download(url, dst)
        sizes[rel] = dst.stat().st_size
        print("ok", rel, dst.stat().st_size, flush=True)
    for name in LORA_FILES:
        hits = [p for p in INPUT.rglob(name) if p.is_file()]
        if not hits:
            raise SystemExit(f"lora not found in /kaggle/input: {name}")
        dst = COMFY / "models/loras" / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(hits[0], dst)
        sizes[name] = dst.stat().st_size
        print("ok lora", name, dst.stat().st_size, hits[0], flush=True)
    return sizes


def start_server():
    log = open(WORK / "comfy.log", "w")
    proc = subprocess.Popen([sys.executable, "main.py", "--listen", "127.0.0.1", "--port", "8188",
                             "--disable-auto-launch", "--gpu-only"],
                            cwd=COMFY, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(300):
        try:
            urllib.request.urlopen(URL + "/system_stats", timeout=5)
            return proc
        except Exception:
            if proc.poll() is not None:
                raise SystemExit("ComfyUI exited:\n" + (WORK / "comfy.log").read_text()[-5000:])
            time.sleep(2)
    raise SystemExit("ComfyUI did not start")


def api(path, payload=None):
    req = urllib.request.Request(URL + path, data=None if payload is None else json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(r.read())


def workflow(image_name):
    return {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "qwen-image-edit-2511-Q4_K_M.gguf"}},
        "2": {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": ["1", 0], "lora_name": "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors",
            "strength_model": 1.0}},
        "2b": {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": ["2", 0], "lora_name": "welnapro_dark54.safetensors", "strength_model": 1.0}},
        "3": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["2b", 0], "shift": 3.1}},
        "4": {"class_type": "CFGNorm", "inputs": {"model": ["3", 0], "strength": 1.0}},
        "5": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": "qwen_2.5_vl_7b_fp8_scaled.safetensors", "type": "qwen_image", "device": "default"}},
        "6": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
        "7": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "8": {"class_type": "ImageScale", "inputs": {"image": ["7", 0], "upscale_method": "lanczos",
                                                     "width": WORK_W, "height": WORK_H, "crop": "disabled"}},
        "9": {"class_type": "VAEEncode", "inputs": {"pixels": ["8", 0], "vae": ["6", 0]}},
        "10": {"class_type": "TextEncodeQwenImageEditPlus", "inputs": {"clip": ["5", 0], "prompt": PROMPT,
                                                                       "image1": ["8", 0]}},
        "11": {"class_type": "TextEncodeQwenImageEditPlus", "inputs": {"clip": ["5", 0], "prompt": " ",
                                                                       "image1": ["8", 0]}},
        "12": {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["10", 0], "latent": ["9", 0]}},
        "13": {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["11", 0], "latent": ["9", 0]}},
        "14": {"class_type": "FluxKontextMultiReferenceLatentMethod", "inputs": {
            "conditioning": ["12", 0], "reference_latents_method": "index_timestep_zero"}},
        "15": {"class_type": "FluxKontextMultiReferenceLatentMethod", "inputs": {
            "conditioning": ["13", 0], "reference_latents_method": "index_timestep_zero"}},
        "16": {"class_type": "KSampler", "inputs": {
            "model": ["4", 0], "positive": ["14", 0], "negative": ["15", 0], "latent_image": ["9", 0],
            "seed": SEED, "steps": STEPS, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple",
            "denoise": 1.0}},
        "17": {"class_type": "VAEDecode", "inputs": {"samples": ["16", 0], "vae": ["6", 0]}},
        "18": {"class_type": "SaveImage", "inputs": {"images": ["17", 0], "filename_prefix": "qie2511"}},
    }


def run_one(src):
    inp = COMFY / "input"
    inp.mkdir(exist_ok=True)
    Image.open(src).convert("RGB").save(inp / f"{src.stem}.png")
    wf = workflow(f"{src.stem}.png")
    info = api("/object_info")
    missing = sorted({n["class_type"] for n in wf.values()} - info.keys())
    if missing:
        raise SystemExit(f"missing ComfyUI nodes: {missing}")
    t = time.time()
    pid = api("/prompt", {"prompt": wf})["prompt_id"]
    while True:
        hist = api(f"/history/{pid}")
        if pid in hist:
            entry = hist[pid]
            if entry.get("status", {}).get("status_str") == "error":
                raise RuntimeError(json.dumps(entry["status"])[:2000])
            imgs = [i for o in entry["outputs"].values() for i in o.get("images", [])]
            if imgs:
                break
        time.sleep(2)
    produced = COMFY / "output" / imgs[0].get("subfolder", "") / imgs[0]["filename"]
    dst = OUT / f"{src.stem}__qie2511.png"
    dst.write_bytes(produced.read_bytes())
    arr = np.asarray(Image.open(dst))
    return {"source": src.name, "output": dst.name, "lora": LORA_TAG or LORA_FILES[0], "size": list(Image.open(dst).size),
            "mean": float(arr.mean()), "seconds": round(time.time() - t, 1)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sizes = setup()
    proc = start_server()
    srcs = sorted((p for p in INPUT.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")
                   and p.name[:1] in ("T", "H")), key=lambda p: p.name)
    print("inputs:", len(srcs), [p.name for p in srcs[:3]], flush=True)
    results = []
    manifest = {"comfyui": COMFY_TAG, "sizes": sizes, "work_size": [WORK_W, WORK_H], "seed": SEED,
                "steps": STEPS, "prompt": PROMPT}
    for src in srcs:
        try:
            results.append(run_one(src))
            print("done", results[-1]["source"], results[-1]["seconds"], flush=True)
        except Exception as e:
            results.append({"source": src.name, "error": str(e)[:2000]})
            print("FAIL", src.name, str(e)[:400], flush=True)
        manifest["results"] = results
        (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    proc.terminate()
    ok = sum(1 for r in results if "output" in r)
    print(f"DONE ok={ok}/{len(results)} setup_min={(time.time()-t0)/60:.1f}", flush=True)


if __name__ == "__main__":
    main()
