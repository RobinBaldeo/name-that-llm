"""Prove the fine-tuning stack works end to end before spending GPU hours on real training.

    python scripts/qwen_smoke_test.py                       # Colab GPU: real Qwen3-Embedding-8B
    python scripts/qwen_smoke_test.py --tiny --wandb-mode disabled   # anywhere, CPU, random 4-layer Qwen3

Steps: load base model (+ LoRA) -> take ONE prompt group from the fold-0 training part -> run a few optimizer
steps -> check the loss is finite and falling, report trainable params / step time / peak VRAM ->
save the trainable weights, scramble them, reload, and check the logits come back identical
(that's the checkpoint/resume path real training will rely on). Exits non-zero if any check fails.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

from ntl.data import load_or_create_folds, load_train
from ntl.labels import LABELS, encode
from ntl.qwen.model import (
    build_classifier,
    count_trainable,
    load_backbone,
    load_tokenizer,
    load_trainables,
    resolve_model_path,
    loss_fn,
    param_groups,
    save_trainables,
    tiny_backbone,
)
from ntl.qwen.text import encode_batch, make_encoder
from ntl.runtime import gpu_profile, load_secrets, project_root
from ntl.svm.config import apply_overrides, load_config
from ntl.wandb_utils import git_commit, init_run


def tiny_setup(cfg: dict):
    """Random miniature Qwen3 on CPU + a character-level 'tokenizer' + two synthetic prompt groups."""
    cfg["model"].update(pool_layers=[1, 2, 3, 4], max_len=128, eos_token_id=1, gradient_checkpointing=False)
    profile = {"device": "cpu", "name": "cpu", "vram_gb": 0.0, "bf16": False, "dtype": torch.float32, "quantize_4bit": False}
    backbone = tiny_backbone(num_layers=4)
    encoder = lambda texts: [[(ord(c) % 1000) + 2 for c in t] for t in texts]  # ids 2..1001 < vocab 1024
    texts = [f"prompt {g}: a passage written by {m}, with its tic{c}." for g in range(2) for c, m in enumerate(LABELS)]
    labels = list(range(len(LABELS))) * 2
    groups = [g for g in range(2) for _ in LABELS]
    return profile, backbone, encoder, 0, texts, labels, groups


def real_setup(cfg: dict, data_dir: Path):
    profile = gpu_profile(cfg["model"].get("quantize", "auto"))
    if profile["device"] != "cuda":
        sys.exit("[smoke] no CUDA GPU visible; use --tiny for a CPU run")
    m = cfg["model"]
    t0 = time.perf_counter()
    path = resolve_model_path(m)  # Kaggle Models download on first use (~16 GB)
    print(f"[smoke] base weights: {m.get('kaggle_handle') or m['model_id']} -> {path} ({time.perf_counter() - t0:.0f}s)")
    tokenizer = load_tokenizer(m)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else m["eos_token_id"]
    t0 = time.perf_counter()
    backbone = load_backbone(m, profile)
    print(f"[smoke] loaded in {time.perf_counter() - t0:.0f}s (dtype={profile['dtype']}, 4-bit={profile['quantize_4bit']})")

    train = load_train(data_dir)
    fold, _ = load_or_create_folds(train, data_dir / "folds.csv")
    part = train[fold.to_numpy() != 0]  # fold-0 *training* part, as real CV would use
    prompt = sorted(part["prompt_id"].unique())[0]
    rows = part[part["prompt_id"] == prompt]
    return profile, backbone, make_encoder(tokenizer), pad_id, rows["text"].tolist(), encode(rows["model"]), [0] * len(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/qwen_emb8b.yaml")
    ap.add_argument("--override", action="append", default=[], help="dotted key=value, e.g. lora.r=8")
    ap.add_argument("--tiny", action="store_true", help="random 4-layer Qwen3 on CPU, synthetic data, no downloads")
    ap.add_argument("--data-dir", default=None, help="default: <project root>/data")
    ap.add_argument("--out-dir", default=None, help="checkpoint dir; default: <project root>/checkpoints")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default=None)
    args = ap.parse_args(argv)

    cfg = apply_overrides(load_config(args.config), args.override)
    seed = int(cfg.get("seed", 42))
    torch.manual_seed(seed)
    np.random.seed(seed)
    if not args.tiny:
        load_secrets()
    root = project_root(mount=not args.tiny)
    out_root = Path(args.out_dir) if args.out_dir else root / "checkpoints"
    data_dir = Path(args.data_dir) if args.data_dir else root / "data"

    if args.tiny:
        profile, backbone, encoder, pad_id, texts, labels, groups = tiny_setup(cfg)
    else:
        profile, backbone, encoder, pad_id, texts, labels, groups = real_setup(cfg, data_dir)

    model = build_classifier(backbone, cfg)
    device = next(model.heads.parameters()).device
    n_train = count_trainable(model)
    tc = cfg["train"]
    opt = torch.optim.AdamW(param_groups(model, tc["lr_lora"], tc["lr_head"], tc.get("weight_decay", 0.0)))
    scaler = torch.amp.GradScaler("cuda", enabled=profile["dtype"] == torch.float16)  # fp16 (T4) needs loss scaling

    m = cfg["model"]
    input_ids, mask = encode_batch(texts, encoder, instruction=m["instruction"], max_len=m["max_len"],
                                   eos_token_id=m["eos_token_id"], pad_token_id=pad_id)
    input_ids, mask = input_ids.to(device), mask.to(device)
    y = torch.tensor(labels, dtype=torch.long, device=device)
    g = torch.tensor(groups, dtype=torch.long, device=device)

    log_cfg = {**cfg, "gpu": {k: str(v) for k, v in profile.items()}, "git_commit": git_commit(), "tiny": args.tiny}
    run, mode = init_run(log_cfg, job_type="smoke", name=f"qwen-smoke-{'tiny' if args.tiny else profile['name'].replace(' ', '')}",
                         mode=args.wandb_mode)
    print(f"[smoke] device={profile['name']} batch={tuple(input_ids.shape)} trainable params={n_train:,} (wandb={mode})")

    if profile["device"] == "cuda":
        torch.cuda.reset_peak_memory_stats()
    steps = args.steps or int(cfg.get("smoke", {}).get("steps", 5))
    losses = []
    model.train()
    for step in range(steps):
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(input_ids, mask, g), y, tc.get("centered_loss_weight", 1.0))
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if profile["device"] == "cuda":
            torch.cuda.synchronize()
        secs = time.perf_counter() - t0
        peak = torch.cuda.max_memory_allocated() / 1024**3 if profile["device"] == "cuda" else 0.0
        losses.append(float(loss.item()))
        run.log({"smoke/loss": losses[-1], "smoke/step_seconds": secs, "smoke/peak_vram_gb": peak})
        print(f"  step {step}: loss={losses[-1]:.4f}  {secs:.1f}s  peak VRAM {peak:.1f} GB")

    # checkpoint round trip: save -> scramble -> load -> logits must match
    model.eval()
    with torch.no_grad():
        ref = model(input_ids, mask, g)["plain"].float()
    ckpt = save_trainables(model, out_root / f"smoke-{run.id}", meta={
        "base_model": m.get("kaggle_handle") or f"{m['model_id']}@{m.get('revision', 'main')}",
        "git_commit": git_commit(), "tiny": args.tiny})
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.add_(torch.randn_like(p) * 0.05)
        scrambled = model(input_ids, mask, g)["plain"].float()
    load_trainables(model, ckpt)
    with torch.no_grad():
        again = model(input_ids, mask, g)["plain"].float()
    diff_scrambled = float((scrambled - ref).abs().max())
    diff_reloaded = float((again - ref).abs().max())

    checks = {
        "loss finite": all(np.isfinite(losses)),
        "loss decreased": losses[-1] < losses[0],
        "scramble changed logits": diff_scrambled > 1e-4,
        "reload restored logits": diff_reloaded <= 1e-4,
    }
    peak = torch.cuda.max_memory_allocated() / 1024**3 if profile["device"] == "cuda" else 0.0
    run.summary.update({"smoke/trainable_params": n_train, "smoke/final_loss": losses[-1],
                        "smoke/peak_vram_gb": peak, "smoke/reload_max_abs_diff": diff_reloaded,
                        **{f"check/{k.replace(' ', '_')}": v for k, v in checks.items()}})
    run.finish()

    print(f"[smoke] checkpoint: {ckpt}")
    print(f"[smoke] reload max |diff| = {diff_reloaded:.2e} (scrambled: {diff_scrambled:.2e})")
    for name, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
