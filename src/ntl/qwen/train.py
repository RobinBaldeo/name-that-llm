"""5-fold prompt-grouped CV fine-tuning of the Qwen style classifier, with W&B logging and resume.

    python -m ntl.qwen.train --config configs/qwen_emb8b.yaml          # Colab GPU, all folds
    python -m ntl.qwen.train --folds 0                                 # just fold 0
    python -m ntl.qwen.train --tiny --wandb-mode disabled              # CPU, random tiny Qwen3, synthetic data

Run it in the background on Colab (`nohup ... &`): it survives the browser bridge dropping and, if the VM itself is
lost, rerunning the same command resumes. Finished folds are skipped, and an unfinished fold restarts from its last
epoch checkpoint. The W&B run is resumed too (same run id).

Layout (on Google Drive under Colab):
    checkpoints/<run_name>/fold{k}/last/   trainables + optimizer after the latest finished epoch
    checkpoints/<run_name>/fold{k}/final/  trainables after the last epoch (for test inference)
    checkpoints/<run_name>/fold{k}/oof.npz validation logits (plain + centered) of fold k
    artifacts/qwen/<run_name>/             oof_plain.npy, oof_centered.npy, oof_ids.csv, labels.json, metrics.json
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import log_softmax

from ntl.data import load_or_create_folds, load_train, make_folds
from ntl.labels import LABELS, N_CLASSES, encode
from ntl.qwen.model import (
    build_classifier,
    count_trainable,
    load_backbone,
    load_trainables,
    loss_fn,
    param_groups,
    save_trainables,
    tiny_backbone,
)
from ntl.qwen.sampler import PromptGroupBatchSampler
from ntl.qwen.text import encode_batch, make_encoder
from ntl.runtime import gpu_profile, load_secrets, project_root
from ntl.svm.config import apply_overrides, load_config
from ntl.svm.model import balanced_acc, per_class_recall, select_temperature, worst_confusions
from ntl.wandb_utils import git_commit, init_run


# --------------------------------------------------------------------------- helpers
def snapshot_trainables(model) -> dict:
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def restore_trainables(model, snap: dict) -> None:
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in snap:
                p.copy_(snap[n].to(device=p.device, dtype=p.dtype))


def cosine_with_warmup(opt, total_steps: int, warmup_steps: int):
    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(opt, factor)


def _replace_dir(tmp: Path, final: Path) -> None:
    """Swap a freshly written checkpoint dir into place (old one removed only after the new one exists)."""
    if final.exists():
        shutil.rmtree(final)
    tmp.rename(final)


class Batcher:
    """Turns row indices into model inputs on the right device."""

    def __init__(self, texts, labels, encoder, mcfg, pad_id, device):
        self.texts, self.labels, self.encoder, self.m, self.pad_id, self.device = texts, labels, encoder, mcfg, pad_id, device

    def __call__(self, rows, group_ids=None):
        ids, mask = encode_batch([self.texts[i] for i in rows], self.encoder, instruction=self.m["instruction"],
                                 max_len=self.m["max_len"], eos_token_id=self.m["eos_token_id"], pad_token_id=self.pad_id)
        g = torch.zeros(len(rows), dtype=torch.long) if group_ids is None else torch.as_tensor(group_ids)
        y = torch.as_tensor(self.labels[rows], dtype=torch.long)
        return ids.to(self.device), mask.to(self.device), g.to(self.device), y.to(self.device)


@torch.no_grad()
def predict(model, batcher: Batcher, rows: np.ndarray, prompts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Plain and centered logits for `rows`, one forward pass per prompt group (centering uses the true group)."""
    was_training = model.training
    model.eval()
    plain = np.zeros((len(rows), N_CLASSES), dtype=np.float32)
    cent = np.zeros_like(plain)
    for p in pd.unique(prompts[rows]):
        local = np.flatnonzero(prompts[rows] == p)
        ids, mask, g, _ = batcher(rows[local])
        out = model(ids, mask, g)
        plain[local] = out["plain"].float().cpu().numpy()
        cent[local] = out["centered"].float().cpu().numpy()
    model.train(was_training)
    return plain, cent


def blend(plain: np.ndarray, cent: np.ndarray, w: float, T: float = 1.0) -> np.ndarray:
    """Log-probability blend of the two heads; w = weight of the centered head."""
    return (1 - w) * log_softmax(plain / T, axis=1) + w * log_softmax(cent / T, axis=1)


# --------------------------------------------------------------------------- one fold
def train_fold(k, model, init_snap, batcher, labels, prompts, fold, cfg, profile, run, fold_dir: Path, verbose=True) -> dict:
    tc = cfg["train"]
    seed = int(cfg.get("seed", 42))
    tr = np.flatnonzero(fold != k)
    va = np.flatnonzero(fold == k)

    restore_trainables(model, init_snap)  # identical starting point for every fold
    torch.manual_seed(seed + k)
    opt = torch.optim.AdamW(param_groups(model, tc["lr_lora"], tc["lr_head"], tc.get("weight_decay", 0.0)))
    sampler = PromptGroupBatchSampler(prompts[tr], seed=seed + k)
    epochs = int(tc["epochs"])
    total = epochs * len(sampler)
    sched = cosine_with_warmup(opt, total, int(total * float(tc.get("warmup_ratio", 0.05))))
    scaler = torch.amp.GradScaler("cuda", enabled=profile["dtype"] == torch.float16)
    trainable = [p for p in model.parameters() if p.requires_grad]

    start_epoch = 0
    last = fold_dir / "last"
    if (last / "meta.json").exists():  # resume after a disconnect
        meta = load_trainables(model, last)
        state = torch.load(last / "optim.pt", map_location="cpu", weights_only=False)
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        start_epoch = int(meta["epoch"]) + 1
        if verbose:
            print(f"[fold {k}] resuming after epoch {meta['epoch']}")

    plain = cent = None
    for epoch in range(start_epoch, epochs):
        sampler.set_epoch(epoch)
        model.train()
        t0, losses = time.perf_counter(), []
        for step, local in enumerate(sampler):
            ids, mask, g, y = batcher(tr[local])
            loss = loss_fn(model(ids, mask, g), y, tc.get("centered_loss_weight", 1.0))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(trainable, float(tc.get("max_grad_norm", 1.0)))
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            losses.append(float(loss.item()))
            row = {"train/loss": losses[-1], "train/lr_lora": sched.get_last_lr()[0], "train/fold": k, "train/epoch": epoch + step / len(sampler)}
            if profile["device"] == "cuda":
                row["train/peak_vram_gb"] = torch.cuda.max_memory_allocated() / 1024**3
            run.log(row)
            if verbose and step % 20 == 0:
                print(f"[fold {k}] epoch {epoch} step {step}/{len(sampler)} loss {losses[-1]:.4f}", flush=True)

        plain, cent = predict(model, batcher, va, prompts)
        y_va = labels[va]
        ep = {
            f"fold{k}/val_bal_acc_plain": balanced_acc(y_va, plain.argmax(1)),
            f"fold{k}/val_bal_acc_centered": balanced_acc(y_va, cent.argmax(1)),
            f"fold{k}/train_loss_epoch": float(np.mean(losses)),
            f"fold{k}/epoch_minutes": (time.perf_counter() - t0) / 60,
        }
        run.log(ep)
        if verbose:
            print(f"[fold {k}] epoch {epoch} done in {ep[f'fold{k}/epoch_minutes']:.1f} min: "
                  f"val bal-acc plain {ep[f'fold{k}/val_bal_acc_plain']:.4f} / centered {ep[f'fold{k}/val_bal_acc_centered']:.4f}", flush=True)

        tmp = fold_dir / "last.tmp"
        save_trainables(model, tmp, meta={"epoch": epoch, "fold": k, "run_name": cfg["run_name"]})
        torch.save({"opt": opt.state_dict(), "sched": sched.state_dict()}, tmp / "optim.pt")
        _replace_dir(tmp, last)

    if plain is None:  # all epochs were already done before the restart
        plain, cent = predict(model, batcher, va, prompts)
    save_trainables(model, fold_dir / "final", meta={"fold": k, "epochs": epochs, "run_name": cfg["run_name"]})
    np.savez(fold_dir / "oof.npz", idx=va, plain=plain, centered=cent)
    shutil.rmtree(last, ignore_errors=True)  # optimizer state no longer needed
    return {"fold": k, "val_bal_acc_plain": balanced_acc(labels[va], plain.argmax(1))}


# --------------------------------------------------------------------------- full CV
def run_training(cfg, train_df, fold, model, batcher_args, profile, ckpt_root: Path, art_root: Path,
                 wandb_mode=None, folds_to_run=None, verbose=True) -> dict:
    run_name = cfg["run_name"]
    ckpt_dir, art_dir = ckpt_root / run_name, art_root / "qwen" / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)

    labels = np.asarray(encode(train_df["model"]), dtype=int)
    prompts = train_df["prompt_id"].astype(str).to_numpy()
    fold = np.asarray(fold, dtype=int)
    n_folds = int(fold.max()) + 1
    batcher = Batcher(train_df["text"].tolist(), labels, *batcher_args)

    id_file = ckpt_dir / "wandb_run_id.txt"
    run_id = id_file.read_text().strip() if id_file.exists() else None
    log_cfg = {**cfg, "gpu": {k: str(v) for k, v in profile.items()}, "git_commit": git_commit(),
               "trainable_params": count_trainable(model)}
    run, mode = init_run(log_cfg, job_type="cv", name=run_name, mode=wandb_mode, run_id=run_id)
    if mode != "disabled":
        id_file.write_text(run.id)
    if verbose:
        print(f"[train] {run_name}: {n_folds} folds, {count_trainable(model):,} trainable params, wandb={mode} ({run.id})", flush=True)

    init_snap = snapshot_trainables(model)
    todo = list(range(n_folds)) if folds_to_run is None else list(folds_to_run)
    trained = []
    for k in todo:
        fdir = ckpt_dir / f"fold{k}"
        if (fdir / "oof.npz").exists():
            if verbose:
                print(f"[fold {k}] already finished; skipping")
            continue
        fdir.mkdir(parents=True, exist_ok=True)
        res = train_fold(k, model, init_snap, batcher, labels, prompts, fold, cfg, profile, run, fdir, verbose)
        run.log({f"fold{k}/final_val_bal_acc_plain": res["val_bal_acc_plain"]})
        trained.append(k)

    done = [k for k in range(n_folds) if (ckpt_dir / f"fold{k}" / "oof.npz").exists()]
    record = {"run_name": run_name, "run_id": run.id, "folds_trained": trained, "folds_done": done}
    if len(done) == n_folds:
        record.update(finalize(cfg, train_df, labels, fold, ckpt_dir, art_dir, run, mode))
    run.finish()
    return record


def finalize(cfg, train_df, labels, fold, ckpt_dir: Path, art_dir: Path, run, mode) -> dict:
    """Assemble OOF logits from all folds, pick head blend + temperature, log metrics and the OOF artifact."""
    n = len(train_df)
    plain = np.zeros((n, N_CLASSES), dtype=np.float32)
    cent = np.zeros_like(plain)
    for k in range(int(fold.max()) + 1):
        z = np.load(ckpt_dir / f"fold{k}" / "oof.npz")
        plain[z["idx"]], cent[z["idx"]] = z["plain"], z["centered"]

    tc = cfg["train"]
    accs = {float(w): balanced_acc(labels, blend(plain, cent, w).argmax(1)) for w in tc.get("centered_weight_grid", [0.0, 0.5, 1.0])}
    best_w = max(accs, key=accs.get)
    best_T, losses = select_temperature(blend(plain, cent, best_w), labels, tc.get("temperature_grid", [0.5, 1.0, 2.0]))
    pred = blend(plain, cent, best_w).argmax(1)
    fold_accs = [balanced_acc(labels[fold == k], pred[fold == k]) for k in range(int(fold.max()) + 1)]
    recalls = per_class_recall(labels, pred)
    summary = {
        "cv/balanced_acc": accs[best_w],
        "cv/balanced_acc_std": float(np.std(fold_accs)),
        "cv/balanced_acc_plain": accs.get(0.0, balanced_acc(labels, plain.argmax(1))),
        "cv/balanced_acc_centered": accs.get(1.0, balanced_acc(labels, cent.argmax(1))),
        "cv/best_centered_weight": best_w,
        "cv/best_T": best_T,
        "cv/logloss": losses[best_T],
        **{f"cv/bal_acc_w{w}": a for w, a in accs.items()},
        **{f"recall/{m}": r for m, r in recalls.items()},
    }
    run.summary.update(summary)

    np.save(art_dir / "oof_plain.npy", plain)
    np.save(art_dir / "oof_centered.npy", cent)
    pd.DataFrame({"id": train_df["id"], "prompt_id": train_df["prompt_id"], "fold": fold, "model": train_df["model"]}).to_csv(
        art_dir / "oof_ids.csv", index=False)
    (art_dir / "labels.json").write_text(json.dumps(LABELS, indent=1))
    (art_dir / "metrics.json").write_text(json.dumps({**summary, "fold_balanced_acc": fold_accs,
                                                      "worst_confusions": worst_confusions(labels, pred)}, indent=1))

    if mode != "disabled":
        import wandb

        run.log({
            "cv/confusion_matrix": wandb.plot.confusion_matrix(y_true=labels.tolist(), preds=pred.tolist(), class_names=LABELS),
            "cv/recall_table": wandb.Table(columns=["model", "recall"], data=sorted(([m, r] for m, r in recalls.items()), key=lambda x: x[1])),
        })
        art = wandb.Artifact(f"qwen-oof-{run.id}", type="oof", metadata={"cv/balanced_acc": accs[best_w], "best_T": best_T,
                                                                         "best_centered_weight": best_w})
        for f in ("oof_plain.npy", "oof_centered.npy", "oof_ids.csv", "labels.json", "metrics.json"):
            art.add_file(str(art_dir / f))
        run.log_artifact(art)
    print(f"[train] CV balanced acc {accs[best_w]:.4f} +/- {np.std(fold_accs):.4f} "
          f"(plain {summary['cv/balanced_acc_plain']:.4f}, centered weight {best_w}, T={best_T}) -> {art_dir}", flush=True)
    return summary


# --------------------------------------------------------------------------- CLI
def tiny_data(n_prompts: int = 10) -> pd.DataFrame:
    rows = [{"id": f"{p:03d}{c:02d}", "prompt_id": f"p{p}", "model": m,
             "text": f"answer {p} " + f"tic{c} " * 3 + "the end."}
            for p in range(n_prompts) for c, m in enumerate(LABELS)]
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/qwen_emb8b.yaml")
    ap.add_argument("--override", action="append", default=[], help="dotted key=value, e.g. train.epochs=3")
    ap.add_argument("--folds", default=None, help="comma list of folds to run (default: all)")
    ap.add_argument("--tiny", action="store_true", help="random 4-layer Qwen3 on CPU with synthetic data")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--root", default=None, help="where checkpoints/ and artifacts/ live (default: project root / Drive)")
    ap.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default=None)
    args = ap.parse_args(argv)

    cfg = apply_overrides(load_config(args.config), args.override)
    torch.manual_seed(int(cfg.get("seed", 42)))
    folds_to_run = [int(x) for x in args.folds.split(",")] if args.folds else None

    if args.tiny:
        cfg["model"].update(pool_layers=[1, 2, 3, 4], max_len=128, eos_token_id=1, gradient_checkpointing=False)
        cfg["run_name"] = cfg.get("run_name", "qwen") + "-tiny"
        profile = {"device": "cpu", "name": "cpu", "vram_gb": 0.0, "bf16": False, "dtype": torch.float32, "quantize_4bit": False}
        backbone, pad_id = tiny_backbone(num_layers=4), 0
        encoder = lambda texts: [[(ord(c) % 1000) + 2 for c in t] for t in texts]
        train_df = tiny_data()
        fold = make_folds(train_df, n_splits=5, seed=42)["fold"].to_numpy()
        root = Path(args.root) if args.root else project_root(mount=False)
    else:
        from transformers import AutoTokenizer

        load_secrets()
        root = Path(args.root) if args.root else project_root()
        data_dir = Path(args.data_dir) if args.data_dir else root / "data"
        profile = gpu_profile(cfg["model"].get("quantize", "auto"))
        if profile["device"] != "cuda":
            sys.exit("[train] no CUDA GPU visible; use --tiny for a CPU run")
        m = cfg["model"]
        tok = AutoTokenizer.from_pretrained(m["model_id"], revision=m.get("revision", "main"))
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else m["eos_token_id"]
        encoder = make_encoder(tok)
        backbone = load_backbone(m, profile)
        train_df = load_train(data_dir)
        fold, _ = load_or_create_folds(train_df, data_dir / "folds.csv")
        fold = fold.to_numpy()

    model = build_classifier(backbone, cfg)
    device = next(model.heads.parameters()).device
    rec = run_training(cfg, train_df, fold, model, (encoder, cfg["model"], pad_id, device), profile,
                       root / "checkpoints", root / "artifacts", wandb_mode=args.wandb_mode, folds_to_run=folds_to_run)
    print(json.dumps({k: v for k, v in rec.items() if not k.startswith("recall/")}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
