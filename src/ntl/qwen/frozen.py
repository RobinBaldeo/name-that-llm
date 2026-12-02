"""Frozen-embedding baseline: the base Qwen3-Embedding-8B *without* fine-tuning + logistic regression, same 5 folds.

Answers "how much does the LoRA fine-tune add?". Features are the same ones the fine-tuned model's heads read
(last-token hidden state at each pool layer, deepest one L2-normalised, each depth standardised), so the only
difference to `ntl.qwen.train` is that the backbone stays as Qwen shipped it.

    python -m ntl.qwen.frozen [--config configs/qwen3_4b_base.yaml]   # Colab GPU: extract (cached on Drive) + CV grid, logs one W&B run
    python -m ntl.qwen.frozen --tiny --wandb-mode disabled

Variants (each with a `plain` and a prompt-`centered` classifier, blended like the fine-tuned heads):
    last  = layer 36 only: the embedding exactly as the model is meant to be used
    multi = all pool layers concatenated (8 x 4096)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import log_softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ntl.data import load_or_create_folds, load_train, make_folds
from ntl.labels import LABELS, encode
from ntl.qwen.model import StyleClassifier, load_backbone, load_tokenizer, tiny_backbone
from ntl.qwen.text import encode_batch, make_encoder
from ntl.runtime import gpu_profile, load_secrets, project_root
from ntl.svm.config import apply_overrides, load_config
from ntl.svm.model import balanced_acc, per_class_recall
from ntl.wandb_utils import git_commit, init_run

RUN_NAME = "qwen-emb8b-frozen-logreg"   # default; a config can set frozen_run_name (e.g. configs/qwen3_4b_base.yaml)
FEATURES_ARTIFACT = "qwen-frozen-features"   # W&B artifact holding features.npy + feature_ids.csv


@torch.no_grad()
def extract_features(backbone, texts, encoder, mcfg, pad_id, batch_size: int = 16, verbose: bool = True) -> np.ndarray:
    """(n, n_depths, hidden) float32 last-token states at the pool layers, for the untouched backbone."""
    pooler = StyleClassifier(backbone, mcfg["pool_layers"], normalize_last=False)  # heads unused; only .pooled()
    pooler.eval()
    device = next(backbone.parameters()).device
    lengths = np.array([len(t) for t in texts])
    order = np.argsort(-lengths)  # similar lengths per batch -> little padding (pooling is padding-invariant)
    out = None
    t0 = time.time()
    for b in range(0, len(order), batch_size):
        rows = order[b:b + batch_size]
        ids, mask = encode_batch([texts[i] for i in rows], encoder, instruction=mcfg["instruction"],
                                 max_len=mcfg["max_len"], eos_token_id=mcfg["eos_token_id"], pad_token_id=pad_id)
        pooled = torch.stack(pooler.pooled(ids.to(device), mask.to(device)), dim=1).float().cpu().numpy()
        if out is None:
            out = np.zeros((len(texts), *pooled.shape[1:]), dtype=np.float32)
        out[rows] = pooled
        if verbose and (b // batch_size) % 20 == 0:
            print(f"[frozen] features {b + len(rows)}/{len(texts)} ({time.time() - t0:.0f}s)", flush=True)
    return out


def prepare(feats: np.ndarray, depths: list[int], normalize_last: bool = True) -> np.ndarray:
    """Pick depth indices, L2-normalise the deepest pool layer, standardise each depth per row (LayerNorm w/o affine)."""
    parts = []
    last = feats.shape[1] - 1
    for d in depths:
        h = feats[:, d, :].astype(np.float64)
        if normalize_last and d == last:
            h = h / np.linalg.norm(h, axis=1, keepdims=True).clip(1e-12)
        h = (h - h.mean(1, keepdims=True)) / np.sqrt(h.var(1, keepdims=True) + 1e-5)
        parts.append(h)
    return np.concatenate(parts, axis=1).astype(np.float32)


def center_rows(X: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Subtract each prompt group's mean (groups never span folds, so this uses no other fold's rows)."""
    out = X.copy()
    for g in pd.unique(groups):
        m = groups == g
        out[m] -= X[m].mean(0)
    return out


def cv_logreg(X, y, fold, C: float, seed: int = 42) -> np.ndarray:
    """OOF log-probabilities (n, 18) in LABELS order."""
    oof = np.zeros((len(y), len(LABELS)), dtype=np.float64)
    for k in range(int(fold.max()) + 1):
        tr, va = fold != k, fold == k
        scaler = StandardScaler().fit(X[tr])
        clf = LogisticRegression(C=C, max_iter=2000, random_state=seed)
        clf.fit(scaler.transform(X[tr]), y[tr])
        lp = np.full((va.sum(), len(LABELS)), -1e9)
        lp[:, clf.classes_] = clf.predict_log_proba(scaler.transform(X[va]))
        oof[va] = lp
    return oof


def run_grid(feats, y, fold, prompts, variants: dict, C_grid, w_grid) -> tuple[list[dict], dict]:
    results, oofs = [], {}
    for name, depths in variants.items():
        X = prepare(feats, depths)
        Xc = center_rows(X, prompts)
        for C in C_grid:
            t0 = time.time()
            plain, cent = cv_logreg(X, y, fold, C), cv_logreg(Xc, y, fold, C)
            accs = {w: balanced_acc(y, ((1 - w) * log_softmax(plain, 1) + w * log_softmax(cent, 1)).argmax(1)) for w in w_grid}
            best_w = max(accs, key=accs.get)
            pred = ((1 - best_w) * plain + best_w * cent).argmax(1)
            fold_accs = [balanced_acc(y[fold == k], pred[fold == k]) for k in range(int(fold.max()) + 1)]
            r = {"variant": name, "C": C, "plain": accs[0.0], "centered": accs[1.0], "best_w": best_w,
                 "balanced_acc": accs[best_w], "std": float(np.std(fold_accs)), "seconds": round(time.time() - t0)}
            print(f"[frozen] {name:5s} C={C:<6} plain {r['plain']:.4f}  centered {r['centered']:.4f}  "
                  f"best (w={best_w}) {r['balanced_acc']:.4f} +/- {r['std']:.4f}  [{r['seconds']}s]", flush=True)
            results.append(r)
            oofs[(name, C)] = (plain, cent, pred)
    return results, oofs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/qwen_emb8b.yaml")
    ap.add_argument("--override", action="append", default=[])
    ap.add_argument("--C", default="0.01,0.1,1.0", help="comma list of logistic-regression C values")
    ap.add_argument("--tiny", action="store_true", help="random 4-layer Qwen3 on CPU with synthetic data")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--root", default=None)
    ap.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default=None)
    args = ap.parse_args(argv)

    cfg = apply_overrides(load_config(args.config), args.override)
    m = cfg["model"]
    if args.tiny:
        from ntl.qwen.train import tiny_data

        m.update(pool_layers=[1, 2, 3, 4], max_len=128, eos_token_id=1)
        train_df = tiny_data()
        fold = make_folds(train_df, n_splits=5, seed=42)["fold"].to_numpy()
        root = Path(args.root) if args.root else project_root(mount=False)
        loader = lambda: (tiny_backbone(num_layers=4), lambda texts: [[(ord(c) % 1000) + 2 for c in t] for t in texts], 0)
        run_name = cfg.get("frozen_run_name", RUN_NAME) + "-tiny"
    else:
        load_secrets()
        root = Path(args.root) if args.root else project_root()
        data_dir = Path(args.data_dir) if args.data_dir else root / "data"
        train_df = load_train(data_dir)
        fold = load_or_create_folds(train_df, data_dir / "folds.csv")[0].to_numpy()
        run_name = cfg.get("frozen_run_name", RUN_NAME)

        def loader():
            profile = gpu_profile(m.get("quantize", "auto"))
            if profile["device"] != "cuda":
                sys.exit("[frozen] no CUDA GPU visible and no cached features; use --tiny for a CPU run")
            tok = load_tokenizer(m)
            pad = tok.pad_token_id if tok.pad_token_id is not None else m["eos_token_id"]
            return load_backbone({**m, "gradient_checkpointing": False}, profile), make_encoder(tok), pad

    art_dir = root / "artifacts" / "qwen" / run_name
    art_dir.mkdir(parents=True, exist_ok=True)
    feat_file = art_dir / "features.npy"
    ids_file = art_dir / "feature_ids.csv"
    extracted = False
    if feat_file.exists() and pd.read_csv(ids_file)["id"].astype(str).tolist() == train_df["id"].astype(str).tolist():
        feats = np.load(feat_file)
        print(f"[frozen] cached features {feats.shape} from {feat_file}", flush=True)
    else:
        backbone, encoder, pad_id = loader()
        feats = extract_features(backbone, train_df["text"].tolist(), encoder, m, pad_id)
        del backbone
        np.save(feat_file, feats)
        train_df[["id"]].to_csv(ids_file, index=False)
        extracted = True

    y = np.asarray(encode(train_df["model"]), dtype=int)
    prompts = train_df["prompt_id"].astype(str).to_numpy()
    n_depths = feats.shape[1]
    variants = {"last": [n_depths - 1], "multi": list(range(n_depths))}
    C_grid = [float(c) for c in args.C.split(",")]
    w_grid = [float(w) for w in cfg["train"].get("centered_weight_grid", [0.0, 0.5, 1.0])]
    if 0.0 not in w_grid or 1.0 not in w_grid:
        w_grid = sorted(set(w_grid) | {0.0, 1.0})

    run, mode = init_run({**cfg, "C_grid": C_grid, "git_commit": git_commit(), "backbone": "frozen"},
                         job_type="frozen", name=run_name, mode=args.wandb_mode)
    if extracted and mode != "disabled":
        # GPU output goes to W&B right away, so all CPU follow-up work (e.g. ntl.qwen.frozen_gbm) can run locally
        import wandb

        fart = wandb.Artifact(cfg.get("features_artifact", FEATURES_ARTIFACT), type="features", metadata={"shape": list(feats.shape), "model": m.get("kaggle_handle")})
        fart.add_file(str(feat_file))
        fart.add_file(str(ids_file))
        run.log_artifact(fart)
    results, oofs = run_grid(feats, y, fold, prompts, variants, C_grid, w_grid)
    best = max(results, key=lambda r: r["balanced_acc"])
    plain, cent, pred = oofs[(best["variant"], best["C"])]
    summary = {"cv/balanced_acc": best["balanced_acc"], "cv/balanced_acc_std": best["std"],
               "cv/balanced_acc_plain": best["plain"], "cv/balanced_acc_centered": best["centered"],
               "cv/best_variant": best["variant"], "cv/best_C": best["C"], "cv/best_centered_weight": best["best_w"],
               **{f"grid/{r['variant']}_C{r['C']}": r["balanced_acc"] for r in results},
               **{f"recall/{k}": v for k, v in per_class_recall(y, pred).items()}}
    run.summary.update(summary)
    np.save(art_dir / "oof_plain.npy", plain.astype(np.float32))
    np.save(art_dir / "oof_centered.npy", cent.astype(np.float32))
    pd.DataFrame({"id": train_df["id"], "prompt_id": train_df["prompt_id"], "fold": fold, "model": train_df["model"]}).to_csv(
        art_dir / "oof_ids.csv", index=False)
    (art_dir / "labels.json").write_text(json.dumps(LABELS, indent=1))
    (art_dir / "metrics.json").write_text(json.dumps({**summary, "grid": results}, indent=1))
    if mode != "disabled":
        import wandb

        run.log({"grid": wandb.Table(dataframe=pd.DataFrame(results))})
        art = wandb.Artifact(f"qwen-frozen-oof-{run.id}", type="oof", metadata={"cv/balanced_acc": best["balanced_acc"]})
        for f in ("oof_plain.npy", "oof_centered.npy", "oof_ids.csv", "labels.json", "metrics.json"):
            art.add_file(str(art_dir / f))
        run.log_artifact(art)
    run.finish()
    print(f"[frozen] best: {best['variant']} C={best['C']} -> CV balanced acc {best['balanced_acc']:.4f} "
          f"(plain {best['plain']:.4f}, centered {best['centered']:.4f}) -> {art_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
