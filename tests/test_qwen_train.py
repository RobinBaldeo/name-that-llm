"""CPU tests for the CV training loop (random tiny Qwen3, synthetic prompt groups)."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

import ntl.qwen.train as T  # noqa: E402


def _run(tmp_path, *extra):
    return T.main(["--tiny", "--wandb-mode", "disabled", "--root", str(tmp_path), *extra])


def test_cosine_with_warmup_shape():
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=1.0)
    sched = T.cosine_with_warmup(opt, total_steps=100, warmup_steps=10)
    lrs = []
    for _ in range(100):
        lrs.append(sched.get_last_lr()[0])
        opt.step()
        sched.step()
    assert lrs[0] < lrs[9] <= 1.0          # warmup rises
    assert max(lrs) == pytest.approx(1.0)
    assert lrs[-1] < 0.01                  # decays to ~0


def test_full_cv_writes_oof(tmp_path):
    # the tiny model's heads read only 4 x 64 features, so it needs (and tolerates) the larger head lr that
    # overshoots on the real 8B model (32,768 features)
    assert _run(tmp_path, "--override", "train.lr_head=1.0e-3") == 0
    art = next((tmp_path / "artifacts" / "qwen").iterdir())
    plain = np.load(art / "oof_plain.npy")
    assert plain.shape == (180, 18) and np.isfinite(plain).all()
    metrics = json.loads((art / "metrics.json").read_text())
    assert metrics["cv/balanced_acc"] > 2 / 18   # learns the synthetic tics, well above chance
    assert len(metrics["fold_balanced_acc"]) == 5
    ckpt = next((tmp_path / "checkpoints").iterdir())
    for k in range(5):
        assert (ckpt / f"fold{k}" / "final" / "adapter.safetensors").exists()
        assert not (ckpt / f"fold{k}" / "last").exists()   # optimizer state cleaned up after a fold finishes


def test_resume_mid_fold(tmp_path, monkeypatch):
    """Crash during epoch 1 of fold 0 -> rerun resumes after epoch 0 instead of starting over."""
    real_predict, calls = T.predict, {"n": 0}

    def crashing_predict(*a, **kw):
        calls["n"] += 1
        if calls["n"] == 2:  # 1st call = epoch-0 eval (checkpoint saved after it), 2nd = epoch-1 eval
            raise RuntimeError("simulated disconnect")
        return real_predict(*a, **kw)

    monkeypatch.setattr(T, "predict", crashing_predict)
    with pytest.raises(RuntimeError, match="simulated disconnect"):
        _run(tmp_path, "--folds", "0")
    fold_dir = next((tmp_path / "checkpoints").iterdir()) / "fold0"
    assert json.loads((fold_dir / "last" / "meta.json").read_text())["epoch"] == 0
    assert not (fold_dir / "oof.npz").exists()

    monkeypatch.setattr(T, "predict", real_predict)
    resumed = []
    real_load = T.load_trainables
    monkeypatch.setattr(T, "load_trainables", lambda m, d: resumed.append(d) or real_load(m, d))
    assert _run(tmp_path, "--folds", "0") == 0
    assert resumed, "second run should have loaded the epoch-0 checkpoint"
    assert (fold_dir / "oof.npz").exists() and not (fold_dir / "last").exists()


def test_finished_folds_are_skipped(tmp_path, capsys):
    assert _run(tmp_path, "--folds", "0") == 0
    assert _run(tmp_path, "--folds", "0,1") == 0
    out = capsys.readouterr().out
    assert "[fold 0] already finished; skipping" in out


def test_frozen_baseline_tiny(tmp_path):
    import ntl.qwen.frozen as F

    args = ["--tiny", "--wandb-mode", "disabled", "--root", str(tmp_path), "--C", "1.0"]
    assert F.main(args) == 0
    art = tmp_path / "artifacts" / "qwen" / (F.RUN_NAME + "-tiny")
    feats = np.load(art / "features.npy")
    assert feats.shape == (180, 4, 64)
    metrics = json.loads((art / "metrics.json").read_text())
    assert {r["variant"] for r in metrics["grid"]} == {"last", "multi"}
    assert np.load(art / "oof_plain.npy").shape == (180, 18)
    assert F.main(args) == 0   # second run reuses the cached features


def test_center_rows():
    import ntl.qwen.frozen as F

    X = np.array([[1.0, 2.0], [3.0, 4.0], [10.0, 10.0]], dtype=np.float32)
    np.testing.assert_allclose(F.center_rows(X, np.array(["a", "a", "b"])), [[-1, -1], [1, 1], [0, 0]])


def test_frozen_gbm_tiny(tmp_path):
    pytest.importorskip("lightgbm")
    pytest.importorskip("catboost")
    import ntl.qwen.frozen_gbm as G

    assert G.main(["--tiny", "--wandb-mode", "disabled", "--out-dir", str(tmp_path), "--threads", "2"]) == 0
    res = {r["classifier"]: r for r in json.loads((tmp_path / "metrics.json").read_text())["results"]}
    assert set(res) == {"logreg", "lgbm", "catboost"}
    assert all(r["balanced_acc"] > 2 / 18 for r in res.values())   # synthetic signal is learnable by all three
    assert np.load(tmp_path / "oof_lgbm_plain.npy").shape == (180, 18)


def test_frozen_uses_config_run_name(tmp_path):
    import ntl.qwen.frozen as F

    assert F.main(["--tiny", "--wandb-mode", "disabled", "--root", str(tmp_path), "--C", "1.0",
                   "--config", "configs/qwen3_4b_base.yaml"]) == 0
    assert (tmp_path / "artifacts" / "qwen" / "qwen3-4b-base-frozen-logreg-tiny" / "metrics.json").exists()
