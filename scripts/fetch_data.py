"""Download the competition data via the Kaggle API, validate it, and build/verify the CV folds.

    python scripts/fetch_data.py                          # locally: ./data (skips download if files exist)
    python scripts/fetch_data.py --data-dir /content/drive/MyDrive/name-that-llm/data   # Colab

Needs KAGGLE_USERNAME / KAGGLE_KEY (env, .env or Colab Secrets) and the competition rules accepted on kaggle.com.
The folds must be identical to the ones the SVM used (checked via `folds_fingerprint` in the config) so that
out-of-fold scores of every model line up row for row when blending.
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

import pandas as pd
import yaml

from ntl.data import folds_fingerprint, load_or_create_folds, load_test, load_train, resolve
from ntl.runtime import load_secrets, project_root

COMPETITION = "name-that-llm"
FILES = ("train.csv", "test.csv", "sample_submission.parquet")
N_TRAIN = 2699


def download(data_dir: Path, force: bool) -> None:
    if not force and all((data_dir / f).exists() for f in FILES):
        print(f"[data] files already in {data_dir}; skipping download (use --force to re-download)")
        return
    load_secrets(verbose=False)
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    data_dir.mkdir(parents=True, exist_ok=True)
    print(f"[data] downloading competition '{COMPETITION}' -> {data_dir}")
    api.competition_download_files(COMPETITION, path=str(data_dir), force=True, quiet=False)
    archive = data_dir / f"{COMPETITION}.zip"
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(data_dir)
    archive.unlink()


def validate(data_dir: Path) -> pd.DataFrame:
    train = load_train(data_dir)  # raises on labels outside ntl.labels.LABELS
    test = load_test(data_dir)
    assert {"id", "prompt_id", "text", "model"} <= set(train.columns), f"train columns: {list(train.columns)}"
    assert {"id", "text"} <= set(test.columns), f"test columns: {list(test.columns)}"
    assert len(train) == N_TRAIN, f"expected {N_TRAIN} train rows, got {len(train)}"
    assert train["id"].is_unique and test["id"].is_unique, "duplicate ids"
    assert (data_dir / "sample_submission.parquet").exists(), "sample_submission.parquet missing"
    print(f"[data] ok: train={len(train)} rows / {train['prompt_id'].nunique()} prompts / "
          f"{train['model'].nunique()} labels; test={len(test)} rows")
    return train


def check_folds(train: pd.DataFrame, data_dir: Path, expected: str | None) -> None:
    path = data_dir / "folds.csv"
    load_or_create_folds(train, path, n_splits=5, seed=42)  # creates it if missing; asserts prompt-grouping
    got = folds_fingerprint(pd.read_csv(path))
    if expected and got != expected:
        sys.exit(
            f"[folds] {path} differs from the SVM folds (fingerprint {got} != {expected}).\n"
            f"        Probably a different scikit-learn version. Upload your local data/folds.csv to {path} and rerun."
        )
    print(f"[folds] ok: {path} (fingerprint {got}{' matches config' if expected else ''})")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/qwen_emb8b.yaml", help="read folds_fingerprint from here")
    ap.add_argument("--data-dir", default=None, help="default: <project root>/data (Google Drive on Colab)")
    ap.add_argument("--force", action="store_true", help="re-download even if files exist")
    args = ap.parse_args(argv)

    data_dir = Path(args.data_dir) if args.data_dir else project_root() / "data"
    expected = yaml.safe_load(resolve(args.config).read_text(encoding="utf-8")).get("folds_fingerprint")
    download(data_dir, args.force)
    train = validate(data_dir)
    check_folds(train, data_dir, expected)


if __name__ == "__main__":
    main()
