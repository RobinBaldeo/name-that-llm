"""Gradient boosting (LightGBM / CatBoost) vs logistic regression on the cached frozen Qwen3-Embedding-8B features.

Trees need few, dense features, so each fold standardises the 8-depth features and reduces them with PCA (fit on the
training part of the fold only). Logistic regression on the *same* PCA features is the control: it separates the effect
of the classifier from the effect of PCA. CPU only; reads `features.npy` written by `python -m ntl.qwen.frozen`.

    python -m ntl.qwen.frozen_gbm                       # fetches the features from W&B (artifact qwen-frozen-features)
    python -m ntl.qwen.frozen_gbm --features-dir <dir with features.npy + feature_ids.csv>
    python -m ntl.qwen.frozen_gbm --tiny --wandb-mode disabled
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_softmax
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ntl.data import load_or_create_folds, load_train
from ntl.labels import LABELS, N_CLASSES, encode
from ntl.qwen.frozen import FEATURES_ARTIFACT, center_rows, prepare
from ntl.svm.model import balanced_acc, per_class_recall
from ntl.wandb_utils import git_commit, init_run

RUN_NAME = "qwen-emb8b-frozen-gbm"
SEED = 42


def make_classifier(kind: str, threads: int, small: bool = False):
    """`small` = few boosting rounds, for the synthetic test only."""
    if kind == "logreg":
        return LogisticRegression(C=0.1, max_iter=3000, random_state=SEED)
    if kind == "lgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(n_estimators=60 if small else 600, learning_rate=0.03, num_leaves=15, min_child_samples=10,
                              colsample_bytree=0.3, subsample=0.8, subsample_freq=1, reg_lambda=1.0,
                              random_state=SEED, n_jobs=threads, verbose=-1)
    if kind == "catboost":
        from catboost import CatBoostClassifier

        # depth 5 + one Newton step per leaf: ~10x faster than the defaults for 18 classes (0.04 s per round)
        return CatBoostClassifier(iterations=50 if small else 1000, learning_rate=0.08, depth=5, leaf_estimation_iterations=1,
                                  border_count=64, loss_function="MultiClass", random_seed=SEED, thread_count=threads,
                                  verbose=0, allow_writing_files=False)
    raise ValueError(kind)


def cv_scores(X, y, fold, kind: str, n_components: int, threads: int, small: bool = False) -> np.ndarray:
    """OOF log-probabilities (n, 18). Scaler + PCA are fit on the training rows of each fold only."""
    oof = np.full((len(y), N_CLASSES), -1e9)
    for k in range(int(fold.max()) + 1):
        tr, va = fold != k, fold == k
        scaler = StandardScaler().fit(X[tr])
        pca = PCA(n_components=min(n_components, tr.sum() - 1, X.shape[1]), random_state=SEED).fit(scaler.transform(X[tr]))
        Ztr, Zva = pca.transform(scaler.transform(X[tr])), pca.transform(scaler.transform(X[va]))
        clf = make_classifier(kind, threads, small).fit(Ztr, y[tr])
        classes = np.asarray(clf.classes_).astype(int).ravel()
        oof[np.ix_(np.flatnonzero(va), classes)] = np.log(np.clip(clf.predict_proba(Zva), 1e-12, None))
    return oof


def fetch_features(dest: Path = Path("artifacts") / "qwen" / "frozen-features") -> Path:
    """Download features.npy + feature_ids.csv from W&B once (the GPU job uploads them); later calls reuse the copy."""
    if not (dest / "features.npy").exists():
        from ntl.wandb_utils import api, project_path

        a = api()
        a.artifact(f"{project_path(a)}/{FEATURES_ARTIFACT}:latest").download(root=str(dest))
    return dest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features-dir", default=None, help="default: download the W&B artifact (cached under artifacts/qwen/)")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--classifiers", default="logreg,lgbm,catboost")
    ap.add_argument("--pca", type=int, default=256)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--out-dir", default=None, help="default: artifacts/qwen/<run name>")
    ap.add_argument("--tiny", action="store_true", help="synthetic features, for tests")
    ap.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default=None)
    args = ap.parse_args(argv)

    if args.tiny:
        from ntl.data import make_folds
        from ntl.qwen.train import tiny_data

        train_df = tiny_data()
        fold = make_folds(train_df, n_splits=5, seed=SEED)["fold"].to_numpy()
        y = np.asarray(encode(train_df["model"]), dtype=int)
        rng = np.random.default_rng(SEED)
        feats = rng.normal(size=(len(y), 2, 32)).astype(np.float32)
        feats[np.arange(len(y)), 0, y] += 3.0  # class signal in one dimension per class
        run_name = RUN_NAME + "-tiny"
    else:
        fdir = Path(args.features_dir) if args.features_dir else fetch_features()
        train_df = load_train(args.data_dir)
        fold = load_or_create_folds(train_df, Path(args.data_dir) / "folds.csv")[0].to_numpy()
        feats = np.load(fdir / "features.npy", mmap_mode="r")
        fid = pd.read_csv(fdir / "feature_ids.csv")["id"].astype(str)
        pos = pd.Series(np.arange(len(fid)), index=fid).loc[train_df["id"].astype(str)].to_numpy()
        feats = np.asarray(feats[pos])
        y = np.asarray(encode(train_df["model"]), dtype=int)
        run_name = RUN_NAME
    prompts = train_df["prompt_id"].astype(str).to_numpy()
    out_dir = Path(args.out_dir) if args.out_dir else Path("artifacts") / "qwen" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    X = prepare(feats, list(range(feats.shape[1])))
    Xc = center_rows(X, prompts)
    del feats
    kinds = [k.strip() for k in args.classifiers.split(",") if k.strip()]
    w_grid = [0.0, 0.25, 0.5, 0.75, 1.0]
    run, mode = init_run({"classifiers": kinds, "pca": args.pca, "git_commit": git_commit(), "backbone": "frozen",
                          "wandb": {"project": "name-that-llm", "group": "qwen", "tags": ["qwen", "frozen", "gbm"]}},
                         job_type="frozen-gbm", name=run_name, mode=args.wandb_mode)
    results, best = [], None
    for kind in kinds:
        t0 = time.time()
        plain = cv_scores(X, y, fold, kind, args.pca, args.threads, args.tiny)
        cent = cv_scores(Xc, y, fold, kind, args.pca, args.threads, args.tiny)
        accs = {w: balanced_acc(y, ((1 - w) * log_softmax(plain, 1) + w * log_softmax(cent, 1)).argmax(1)) for w in w_grid}
        bw = max(accs, key=accs.get)
        pred = ((1 - bw) * log_softmax(plain, 1) + bw * log_softmax(cent, 1)).argmax(1)
        fold_accs = [balanced_acc(y[fold == k], pred[fold == k]) for k in range(int(fold.max()) + 1)]
        r = {"classifier": kind, "plain": accs[0.0], "centered": accs[1.0], "best_w": bw, "balanced_acc": accs[bw],
             "std": float(np.std(fold_accs)), "minutes": round((time.time() - t0) / 60, 1)}
        results.append(r)
        print(f"[gbm] {kind:8s} plain {r['plain']:.4f}  centered {r['centered']:.4f}  best (w={bw}) "
              f"{r['balanced_acc']:.4f} +/- {r['std']:.4f}  [{r['minutes']} min]", flush=True)
        np.save(out_dir / f"oof_{kind}_plain.npy", plain.astype(np.float32))
        np.save(out_dir / f"oof_{kind}_centered.npy", cent.astype(np.float32))
        run.summary.update({f"{kind}/balanced_acc": r["balanced_acc"], f"{kind}/plain": r["plain"],
                            f"{kind}/centered": r["centered"], **{f"{kind}/recall/{m}": v for m, v in per_class_recall(y, pred).items()}})
        if best is None or r["balanced_acc"] > best["balanced_acc"]:
            best = r
    run.summary.update({"cv/balanced_acc": best["balanced_acc"], "cv/best_classifier": best["classifier"]})
    pd.DataFrame({"id": train_df["id"], "prompt_id": train_df["prompt_id"], "fold": fold, "model": train_df["model"]}).to_csv(
        out_dir / "oof_ids.csv", index=False)
    (out_dir / "labels.json").write_text(json.dumps(LABELS, indent=1))
    (out_dir / "metrics.json").write_text(json.dumps({"pca": args.pca, "results": results}, indent=1))
    if mode != "disabled":
        import wandb

        run.log({"results": wandb.Table(dataframe=pd.DataFrame(results))})
        art = wandb.Artifact(f"qwen-frozen-gbm-oof-{run.id}", type="oof", metadata={"results": results})
        for f in sorted(out_dir.iterdir()):
            art.add_file(str(f))
        run.log_artifact(art)
    run.finish()
    return 0


if __name__ == "__main__":
    sys.exit(main())
