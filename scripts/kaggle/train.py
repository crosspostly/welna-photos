"""Probe v2: Qwen-Image-Edit-2511 LoRA on Kaggle T4, python 3.11 via micromamba.

Kaggle's default image is python 3.13; ai-toolkit deps (scipy/av/torchao) fail there.
Recipe proven earlier: micromamba py311 + torch 2.11 + ai-toolkit requirements.txt.
Model comes from a Kaggle Model source (mounted, 54 GB, not counted against 20 GB working disk).
"""
import glob
import json
import os
import subprocess
import sys

ARCH = "qwen_image_edit_plus"
STEPS = 600
RES = 512
PY = "/tmp/py311/bin/python"


def run(cmd, **kw):
    print("+", cmd[:220], flush=True)
    kw.pop("shell", None)
    return subprocess.run(cmd, shell=True, executable="/bin/bash", **kw)


def find_model_dir():
    for c in glob.glob("/kaggle/input/**/model_index.json", recursive=True):
        return os.path.dirname(c)
    for c in glob.glob("/kaggle/input/**/config.json", recursive=True):
        d = os.path.dirname(c)
        if glob.glob(os.path.join(d, "*.safetensors")):
            return d
    return None


def main():
    res = {"ok": False}
    run("nvidia-smi --query-gpu=name,memory.total --format=csv", stdout=sys.stdout)
    md = find_model_dir() or "Qwen/Qwen-Image-Edit-2511"
    print("model dir:", md, flush=True)
    res["model_dir"] = md

    print("=== python 3.11 ===", flush=True)
    if not os.path.exists(PY):
        run("cd /tmp && curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj bin/micromamba", stdout=sys.stdout)
        run("/tmp/bin/micromamba create -y -q -p /tmp/py311 python=3.11 pip -c conda-forge", stdout=sys.stdout)
    run(f"{PY} -V", stdout=sys.stdout)

    print("=== ai-toolkit ===", flush=True)
    if not os.path.isdir("/tmp/aitk"):
        run("cd /tmp && rm -rf aitk && git clone --depth 1 https://github.com/ostris/ai-toolkit.git aitk", stdout=sys.stdout)
    run(f"{PY} -m pip install -q torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 2>&1 | tail -3", stdout=sys.stdout)
    r = run(f"cd /tmp/aitk && {PY} -m pip install -q -r requirements.txt 2>&1 | tail -8", stdout=sys.stdout)
    res["pip_rc"] = r.returncode
    run(f"{PY} -c \"import av, oyaml, torchao, transformers, torch; print('deps ok', torch.__version__)\"", stdout=sys.stdout)

    cfg = {
        "job": "extension",
        "config": {
            "name": "welna_dark54_kaggle",
            "process": [{
                "type": "sd_trainer",
                "training_folder": "/kaggle/working/out",
                "device": "cuda:0",
                "trigger_word": "welnapro",
                "network": {"type": "lora", "linear": 16, "linear_alpha": 16},
                "save": {"dtype": "float16", "save_every": 100, "max_step_saves_to_keep": 3},
                "datasets": [{
                    "folder_path": "/kaggle/input/welna-dark54-v2/target",
                    "control_path": "/kaggle/input/welna-dark54-v2/control",
                    "caption_ext": "txt",
                    "caption_dropout_rate": 0.0,
                    "shuffle_tokens": False,
                    "cache_latents_to_disk": True,
                    "resolution": [RES],
                }],
                "train": {
                    "batch_size": 1,
                    "steps": STEPS,
                    "gradient_accumulation_steps": 1,
                    "train_unet": True,
                    "train_text_encoder": False,
                    "gradient_checkpointing": True,
                    "noise_scheduler": "flowmatch",
                    "optimizer": "adamw8bit",
                    "lr": 3e-5,
                    "dtype": "fp16",
                },
                "model": {
                    "name_or_path": md,
                    "arch": ARCH,
                    "quantize": True,
                    "qtype": "nf4",
                    "quantize_te": True,
                    "qtype_te": "nf4",
                    "low_vram": True,
                },
                "sample": {"sampler": "flowmatch", "sample_every": 100000,
                           "width": RES, "height": RES, "prompts": []},
            }],
        },
    }

    import numpy as np
    from PIL import Image
    for sub in ("control", "target"):
        os.makedirs(f"/kaggle/working/ds/{sub}", exist_ok=True)
    ctrl = (np.random.rand(RES, RES, 3) * 40 + 55).astype(np.uint8)
    tgt = (np.random.rand(RES, RES, 3) * 40 + 140).astype(np.uint8)
    Image.fromarray(ctrl).save("/kaggle/input/welna-dark54-v2/control/p.jpg")
    Image.fromarray(tgt).save("/kaggle/input/welna-dark54-v2/target/p.jpg")
    open("/kaggle/input/welna-dark54-v2/target/p.txt", "w").write(
        "welnapro hotel interior, daylight, natural wood, professional photograph")

    cfg_path = "/tmp/aitk/probe.json"
    json.dump(cfg, open(cfg_path, "w"), indent=1)
    print("=== train ===", flush=True)
    r = run(f"set -o pipefail; cd /tmp/aitk && {PY} run.py {cfg_path} 2>&1 "
            f"| tee /kaggle/working/train.log | grep -E 'it/s|s/it|Error|error|OOM|out of memory|VRAM|CUDA' | tail -40",
            stdout=sys.stdout)
    log = ""
    try:
        log = open("/kaggle/working/train.log", errors="replace").read()
    except Exception:
        pass
    res.update({
        "ok": r.returncode == 0,
        "returncode": r.returncode,
        "oom": "out of memory" in log.lower(),
        "steps": [ln.strip() for ln in log.splitlines() if "s/it" in ln or "it/s" in ln][-3:],
        "last": log.strip().splitlines()[-8:],
    })
    json.dump(res, open("/kaggle/working/result.json", "w"), indent=1)
    print(json.dumps(res, ensure_ascii=False)[:1500], flush=True)


if __name__ == "__main__":
    main()
