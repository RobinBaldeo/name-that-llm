"""Qwen backbone + LoRA + multi-depth last-token pooling + plain / prompt-centered heads.

    text ─▶ backbone (frozen) + LoRA ─▶ hidden states at `pool_layers`
         ─▶ last-token vector per layer ─▶ LayerNorm each ─▶ concat (n_layers × hidden)
         ├─▶ plain head:    Linear ─▶ 18 logits
         └─▶ centered head: subtract the mean over the passage's prompt group ─▶ Linear ─▶ 18 logits

Logit columns follow `ntl.labels.LABELS`. Only LoRA, the LayerNorms and the heads are trained / saved.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from ntl.labels import LABELS, N_CLASSES


# --------------------------------------------------------------------------- backbone
def _dtype_kwarg(dtype) -> dict:
    """transformers>=4.56 takes `dtype=`; older versions silently ignore it (and load fp32!), so use `torch_dtype=`."""
    import transformers

    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    return {"dtype": dtype} if (major, minor) >= (4, 56) else {"torch_dtype": dtype}


KAGGLE_MODELS = Path("/kaggle/input/models")


def kagglehub_cache_dir(handle: str) -> Path:
    import os

    root = Path(os.environ.get("KAGGLEHUB_CACHE", Path.home() / ".cache" / "kagglehub"))
    return root / "models" / handle


def model_dir_complete(path: Path) -> bool:
    """True if `path` has config + tokenizer.json + every weight shard, each as long as its safetensors header says.

    Catches truncated downloads without hashing 16 GB.
    """
    import struct

    path = Path(path)
    if not ((path / "config.json").exists() and (path / "tokenizer.json").exists()):
        return False
    index = path / "model.safetensors.index.json"
    shards = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists() else ["model.safetensors"]
    for name in shards:
        f = path / name
        if not f.exists():
            return False
        with open(f, "rb") as fh:
            head = fh.read(8)
            if len(head) < 8:
                return False
            n = struct.unpack("<Q", head)[0]
            hdr = json.loads(fh.read(n))
        need = 8 + n + max(v["data_offsets"][1] for k, v in hdr.items() if k != "__metadata__")
        if f.stat().st_size != need:
            return False
    return True


def resolve_model_path(mcfg: dict) -> str:
    """Local directory (or HF id) of the base weights.

    With `kaggle_handle` (owner/model/framework/variation/version), in this order:
      1. the copy attached to a Kaggle notebook (/kaggle/input/models/<handle>)
      2. a complete copy already in the kagglehub cache (skips re-downloading 16 GB)
      3. kagglehub.model_download(handle). If that raises but the files it needs did arrive, use them anyway:
         Kaggle's copy of Qwen3-Embedding-8B lists a vocab.json whose download always fails (HTTP "1994"), and
         tokenizer.json makes vocab.json unnecessary.
    The result is cached in `mcfg["_resolved_path"]` so tokenizer and model resolve once.
    """
    if mcfg.get("_resolved_path"):
        return mcfg["_resolved_path"]
    handle = mcfg.get("kaggle_handle")
    if not handle:
        path = mcfg["model_id"]
    elif (KAGGLE_MODELS / handle / "config.json").exists():
        path = str(KAGGLE_MODELS / handle)
    elif model_dir_complete(kagglehub_cache_dir(handle)):
        path = str(kagglehub_cache_dir(handle))
    else:
        import kagglehub

        try:
            path = kagglehub.model_download(handle)
        except Exception as err:
            cache = kagglehub_cache_dir(handle)
            if not model_dir_complete(cache):
                raise
            print(f"[model] kagglehub reported {type(err).__name__} ({err}); weights + tokenizer.json are complete "
                  f"in {cache}, using them")
            path = str(cache)
    mcfg["_resolved_path"] = path
    return path


def _hf_kwargs(mcfg: dict) -> dict:
    """`revision` only applies to HF Hub ids, not to local (Kaggle) directories."""
    return {} if mcfg.get("kaggle_handle") else {"revision": mcfg.get("revision", "main")}


def load_tokenizer(mcfg: dict):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(resolve_model_path(mcfg), **_hf_kwargs(mcfg))


def load_backbone(mcfg: dict, profile: dict):
    """Load the pretrained base model (no LM head) for training.

    `profile` comes from `ntl.runtime.gpu_profile()`: dtype bf16/fp16 and whether to load 4-bit (QLoRA).
    """
    from transformers import AutoModel

    kw = {**_hf_kwargs(mcfg), "attn_implementation": mcfg.get("attn_implementation", "sdpa")}
    kw.update(_dtype_kwarg(profile["dtype"]))
    if profile["quantize_4bit"]:
        from transformers import BitsAndBytesConfig

        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=profile["dtype"],
        )
    if profile["device"] == "cuda":
        kw["device_map"] = {"": 0}
    model = AutoModel.from_pretrained(resolve_model_path(mcfg), **kw)
    model.config.use_cache = False
    gc_kwargs = {"use_reentrant": False}
    if profile["quantize_4bit"]:
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=mcfg.get("gradient_checkpointing", True), gradient_checkpointing_kwargs=gc_kwargs
        )
    elif mcfg.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gc_kwargs)
        model.enable_input_require_grads()
    return model


def tiny_backbone(num_layers: int = 4, hidden: int = 64, vocab: int = 1024, seed: int = 42):
    """Randomly initialised miniature Qwen3 (same architecture, no download) for CPU tests."""
    from transformers import Qwen3Config, Qwen3Model

    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=vocab,
        hidden_size=hidden,
        intermediate_size=hidden * 2,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=hidden // 4,
        max_position_embeddings=1024,
        use_cache=False,
    )
    return Qwen3Model(cfg)


def add_lora(backbone, lcfg: dict):
    """Wrap the frozen backbone with LoRA adapters on every listed linear layer."""
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(
        r=int(lcfg["r"]),
        lora_alpha=int(lcfg["alpha"]),
        lora_dropout=float(lcfg.get("dropout", 0.0)),
        target_modules=list(lcfg["target_modules"]),
        bias="none",
    )
    return get_peft_model(backbone, config)


# --------------------------------------------------------------------------- heads
def center_by_group(feats: torch.Tensor, group_ids: torch.Tensor) -> torch.Tensor:
    """feats - mean(feats over rows sharing the same group id)."""
    _, inv = torch.unique(group_ids, return_inverse=True)
    n_groups = int(inv.max()) + 1
    sums = torch.zeros(n_groups, feats.shape[1], dtype=feats.dtype, device=feats.device).index_add_(0, inv, feats)
    counts = torch.bincount(inv, minlength=n_groups).to(feats.dtype).unsqueeze(1)
    return feats - (sums / counts)[inv]


class Heads(nn.Module):
    def __init__(self, n_depths: int, hidden: int, n_classes: int = N_CLASSES, normalize_last: bool = True):
        super().__init__()
        self.normalize_last = normalize_last
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(n_depths))
        self.plain = nn.Linear(n_depths * hidden, n_classes)
        self.centered = nn.Linear(n_depths * hidden, n_classes)

    def features(self, pooled: list[torch.Tensor]) -> torch.Tensor:
        out = []
        for i, h in enumerate(pooled):
            h = h.float()
            if self.normalize_last and i == len(pooled) - 1:
                h = F.normalize(h, dim=-1)
            out.append(self.norms[i](h))
        return torch.cat(out, dim=-1)

    def forward(self, feats: torch.Tensor, group_ids: torch.Tensor) -> dict:
        return {"plain": self.plain(feats), "centered": self.centered(center_by_group(feats, group_ids))}


class StyleClassifier(nn.Module):
    """LoRA-wrapped backbone + pooler + heads. forward() returns plain / centered logits and the features."""

    def __init__(self, backbone, pool_layers, normalize_last: bool = True):
        super().__init__()
        self.backbone = backbone
        n_layers = backbone.config.num_hidden_layers
        self.pool_layers = [int(d) for d in pool_layers]
        bad = [d for d in self.pool_layers if not 1 <= d <= n_layers]
        if bad:
            raise ValueError(f"pool_layers {bad} outside 1..{n_layers}")
        device = next(backbone.parameters()).device
        self.heads = Heads(len(self.pool_layers), backbone.config.hidden_size, N_CLASSES, normalize_last).to(device)

    def pooled(self, input_ids, attention_mask) -> list[torch.Tensor]:
        # Positions count real tokens only, so a passage gets the same positions however much left padding it has.
        position_ids = (attention_mask.long().cumsum(-1) - 1).clamp(min=0)
        out = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            output_hidden_states=True,
            use_cache=False,
        )
        hs = out.hidden_states  # (embeddings, layer 1, ..., layer N)
        return [hs[d][:, -1, :] for d in self.pool_layers]  # left padding -> last position is the EOS token

    def forward(self, input_ids, attention_mask, group_ids) -> dict:
        feats = self.heads.features(self.pooled(input_ids, attention_mask))
        out = self.heads(feats, group_ids.to(feats.device))
        out["features"] = feats
        return out


def build_classifier(backbone, cfg: dict) -> StyleClassifier:
    return StyleClassifier(add_lora(backbone, cfg["lora"]), cfg["model"]["pool_layers"], cfg["model"].get("normalize_last", True))


# --------------------------------------------------------------------------- training helpers
def loss_fn(out: dict, labels: torch.Tensor, centered_weight: float = 1.0) -> torch.Tensor:
    labels = labels.to(out["plain"].device)
    return F.cross_entropy(out["plain"], labels) + centered_weight * F.cross_entropy(out["centered"], labels)


def param_groups(model: StyleClassifier, lr_lora: float, lr_head: float, weight_decay: float = 0.0) -> list[dict]:
    lora = [p for n, p in model.backbone.named_parameters() if p.requires_grad]
    head = list(model.heads.parameters())
    return [
        {"params": lora, "lr": lr_lora, "weight_decay": weight_decay},
        {"params": head, "lr": lr_head, "weight_decay": weight_decay},
    ]


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --------------------------------------------------------------------------- checkpoints
def save_trainables(model: StyleClassifier, out_dir: str | Path, meta: dict | None = None) -> Path:
    """Write adapter.safetensors (LoRA), heads.safetensors and meta.json. The frozen base is not saved."""
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cpu = lambda sd: {k: v.detach().contiguous().cpu() for k, v in sd.items()}
    save_file(cpu(get_peft_model_state_dict(model.backbone)), str(out / "adapter.safetensors"))
    save_file(cpu(model.heads.state_dict()), str(out / "heads.safetensors"))
    info = {"labels": LABELS, "pool_layers": model.pool_layers, **(meta or {})}
    (out / "meta.json").write_text(json.dumps(info, indent=1, default=str))
    return out


def load_trainables(model: StyleClassifier, ckpt_dir: str | Path) -> dict:
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    ckpt = Path(ckpt_dir)
    meta = json.loads((ckpt / "meta.json").read_text())
    if meta.get("labels") != LABELS:
        raise ValueError("checkpoint label order differs from ntl.labels.LABELS")
    device = next(model.heads.parameters()).device
    set_peft_model_state_dict(model.backbone, load_file(str(ckpt / "adapter.safetensors")))
    model.heads.load_state_dict(load_file(str(ckpt / "heads.safetensors"), device=str(device)))
    return meta
