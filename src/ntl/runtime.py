"""Where am I running, which credentials do I have, where do files go, what GPU is this.

Works the same locally (Windows, repo-relative paths, secrets from `.env`) and on Google Colab
(Drive-backed paths, secrets from the Colab "Secrets" panel). Secret *values* are never printed.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from ntl.data import REPO_ROOT
from ntl.wandb_utils import load_env

# Names looked up in Colab Secrets (and the environment / .env).
SECRET_NAMES = (
    "WANDB_API_KEY",
    "WB_API_KEY",       # alias, mapped to WANDB_API_KEY by load_env()
    "WANDB_BASE_URL",   # W&B host; this account lives on https://api.forge.coreweave.com
    "WANDB_ENTITY",
    "KAGGLE_API_TOKEN", # kaggle>=2: one token from kaggle.com -> Settings -> API -> Generate New Token
    "KAGGLE_USERNAME",  # legacy alternative to KAGGLE_API_TOKEN (old kaggle.json username + key)
    "KAGGLE_KEY",
    "HF_TOKEN",
)
# What the smoke test / training needs; Kaggle (data + base model) is checked separately (new token OR legacy pair).
# HF_TOKEN is optional: base weights come from Kaggle Models.
REQUIRED = ("WANDB_API_KEY", "WANDB_BASE_URL")


def kaggle_credentials_present() -> bool:
    env = os.environ
    return bool(env.get("KAGGLE_API_TOKEN") or (env.get("KAGGLE_USERNAME") and env.get("KAGGLE_KEY")))

DRIVE_MOUNT = Path("/content/drive")
DRIVE_PROJECT = DRIVE_MOUNT / "MyDrive" / "name-that-llm"
SUBDIRS = ("data", "artifacts", "checkpoints")


def is_colab() -> bool:
    if "google.colab" in sys.modules:
        return True
    try:
        import importlib.util

        return importlib.util.find_spec("google.colab") is not None
    except (ImportError, ValueError):
        return False


def load_secrets(verbose: bool = True) -> dict[str, bool]:
    """Copy secrets into os.environ (Colab Secrets → env), then apply `.env` + W&B aliasing.

    Existing environment variables win. Returns {name: present} for the names in SECRET_NAMES.
    """
    if is_colab():
        from google.colab import userdata

        for name in SECRET_NAMES:
            if os.environ.get(name):
                continue
            try:
                value = userdata.get(name)
            except Exception:  # SecretNotFoundError / NotebookAccessError: secret absent or access not granted
                value = None
            if value:
                os.environ[name] = value
    load_env()  # .env (local) + WB_API_KEY -> WANDB_API_KEY
    status = {name: bool(os.environ.get(name)) for name in SECRET_NAMES}
    # Locally the W&B host is already known from `wandb login` (netrc); a fresh Colab VM needs it spelled out.
    required = REQUIRED if is_colab() else tuple(n for n in REQUIRED if n != "WANDB_BASE_URL")
    if verbose:
        for name in SECRET_NAMES:
            flag = "ok " if status[name] else ("MISSING" if name in required else "-  ")
            print(f"  [{flag}] {name}")
        print(f"  [{'ok ' if kaggle_credentials_present() else 'MISSING'}] Kaggle credentials (KAGGLE_API_TOKEN, or KAGGLE_USERNAME + KAGGLE_KEY)")
        missing = [n for n in required if not status[n]]
        if not kaggle_credentials_present():
            missing.append("KAGGLE_API_TOKEN")
        if missing:
            where = "Colab Secrets (key icon, enable 'Notebook access')" if is_colab() else ".env / environment"
            print(f"  -> add {', '.join(missing)} to {where}")
    return status


def project_root(mount: bool = True) -> Path:
    """Persistent root for data / artifacts / checkpoints.

    Colab: MyDrive/name-that-llm on Google Drive (survives disconnects). Locally: the repo root.
    """
    if not is_colab():
        return REPO_ROOT
    if mount and not (DRIVE_MOUNT / "MyDrive").exists():
        from google.colab import drive

        drive.mount(str(DRIVE_MOUNT))
    for sub in SUBDIRS:
        (DRIVE_PROJECT / sub).mkdir(parents=True, exist_ok=True)
    return DRIVE_PROJECT


def gpu_profile(quantize: str = "auto", full_precision_min_gb: float = 20.0) -> dict:
    """Pick dtype / quantisation for the visible GPU.

    bf16 where supported (A100, L4, H100), else fp16 (T4). An 8B model in 16-bit needs ~15 GB of weights plus
    activations: it fits on L4 (24 GB) / A100, not on T4 (15 GB). `quantize`:
      "auto"  -> 4-bit (QLoRA) only below `full_precision_min_gb` of VRAM
      "none"  -> always 16-bit;   "4bit" -> always 4-bit (e.g. if 16-bit runs out of memory)
    """
    import torch

    if not torch.cuda.is_available():
        return {"device": "cpu", "name": "cpu", "vram_gb": 0.0, "bf16": False, "dtype": torch.float32, "quantize_4bit": False}
    if quantize not in ("auto", "none", "4bit"):
        raise ValueError(f"quantize must be auto / none / 4bit, got {quantize!r}")
    props = torch.cuda.get_device_properties(0)
    vram = props.total_memory / 1024**3
    bf16 = torch.cuda.is_bf16_supported()
    q4 = {"auto": vram < full_precision_min_gb, "none": False, "4bit": True}[quantize]
    return {
        "device": "cuda",
        "name": props.name,
        "vram_gb": round(vram, 1),
        "bf16": bf16,
        "dtype": torch.bfloat16 if bf16 else torch.float16,
        "quantize_4bit": q4,
    }
