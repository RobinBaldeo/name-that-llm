"""CPU tests for the Qwen fine-tuning code, using a random 4-layer Qwen3 (no downloads)."""

import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from ntl.labels import LABELS, N_CLASSES  # noqa: E402
from ntl.qwen.model import (  # noqa: E402
    build_classifier,
    center_by_group,
    load_trainables,
    save_trainables,
    tiny_backbone,
)
from ntl.qwen.sampler import PromptGroupBatchSampler  # noqa: E402
from ntl.qwen.text import encode_batch  # noqa: E402
from ntl.svm.config import load_config  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
ENC = lambda texts: [[(ord(c) % 1000) + 2 for c in t] for t in texts]  # char-level stand-in tokenizer
KW = dict(instruction="Instruct: x\nQuery: ", max_len=64, eos_token_id=1, pad_token_id=0)


@pytest.fixture
def cfg():
    c = load_config("configs/qwen_emb8b.yaml")
    c["model"]["pool_layers"] = [1, 2, 3, 4]
    return c


@pytest.fixture
def model(cfg):
    m = build_classifier(tiny_backbone(num_layers=4), cfg)
    m.eval()
    return m


def test_encode_batch_left_pads_and_ends_with_eos():
    ids, mask = encode_batch(["ab", "abcdef"], ENC, **KW)
    assert ids.shape == mask.shape and ids.shape[0] == 2
    assert (ids[:, -1] == 1).all(), "every row must end with EOS"
    assert mask[0, 0] == 0 and mask[1].all(), "short row is left-padded, long row is not"
    assert int(mask[0].sum()) == int(mask[1].sum()) - 4


def test_truncation_keeps_eos():
    ids, _ = encode_batch(["x" * 500], ENC, **{**KW, "max_len": 32})
    assert ids.shape[1] == 32 and ids[0, -1] == 1


def test_pooling_is_padding_invariant(model):
    """A passage must get the same features alone and inside a left-padded batch."""
    short, long = "short passage.", "a much longer passage with plenty more characters in it."
    with torch.no_grad():
        ids1, m1 = encode_batch([short], ENC, **KW)
        alone = model(ids1, m1, torch.tensor([0]))["features"]
        ids2, m2 = encode_batch([short, long], ENC, **KW)
        batched = model(ids2, m2, torch.tensor([0, 1]))["features"][:1]
    torch.testing.assert_close(alone, batched, atol=1e-4, rtol=1e-4)


def test_center_by_group():
    f = torch.tensor([[1.0, 2.0], [3.0, 4.0], [10.0, 10.0]])
    out = center_by_group(f, torch.tensor([7, 7, 3]))
    torch.testing.assert_close(out, torch.tensor([[-1.0, -1.0], [1.0, 1.0], [0.0, 0.0]]))


def test_logit_shapes(model):
    ids, mask = encode_batch(["a", "b", "c"], ENC, **KW)
    out = model(ids, mask, torch.tensor([0, 0, 1]))
    assert out["plain"].shape == (3, N_CLASSES) and out["centered"].shape == (3, N_CLASSES)
    assert out["features"].shape == (3, 4 * 64)


def test_only_lora_and_heads_are_trainable(model):
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    assert names, "nothing trainable"
    assert all("lora_" in n or n.startswith("heads.") for n in names), [n for n in names if "lora_" not in n][:5]
    frozen = [n for n, p in model.named_parameters() if not p.requires_grad]
    assert any("embed_tokens" in n for n in frozen)


def test_save_load_roundtrip(model, tmp_path):
    ids, mask = encode_batch(["one passage", "another one"], ENC, **KW)
    g = torch.tensor([0, 0])
    with torch.no_grad():
        for p in model.parameters():  # LoRA B starts at zero; make the adapter non-trivial first
            if p.requires_grad:
                p.add_(torch.randn_like(p) * 0.05)
        ref = model(ids, mask, g)["plain"]
    ckpt = save_trainables(model, tmp_path / "ckpt", meta={"note": "test"})
    assert {p.name for p in ckpt.iterdir()} == {"adapter.safetensors", "heads.safetensors", "meta.json"}
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.add_(torch.randn_like(p))
        assert not torch.allclose(model(ids, mask, g)["plain"], ref)
    meta = load_trainables(model, ckpt)
    assert meta["labels"] == LABELS and meta["note"] == "test"
    with torch.no_grad():
        torch.testing.assert_close(model(ids, mask, g)["plain"], ref)


def test_sampler_yields_whole_groups_reproducibly():
    prompts = ["p1"] * 3 + ["p2"] * 2 + ["p3"] * 4
    s = PromptGroupBatchSampler(prompts, seed=42)
    batches = list(s)
    assert sorted(len(b) for b in batches) == [2, 3, 4]
    assert all(len({prompts[i] for i in b}) == 1 for b in batches)
    assert sorted(i for b in batches for i in b) == list(range(len(prompts)))
    assert batches == list(PromptGroupBatchSampler(prompts, seed=42))
    s.set_epoch(1)
    assert len(list(s)) == 3


def test_resolve_model_path_prefers_attached_kaggle_copy(tmp_path, monkeypatch):
    import sys
    import types

    import ntl.qwen.model as M

    handle = "qwen-lm/qwen-3-embedding/transformers/8b/1"
    # 1) inside a Kaggle notebook with the model attached -> use /kaggle/input/models/<handle>, no download
    attached = tmp_path / "models" / handle
    attached.mkdir(parents=True)
    (attached / "config.json").write_text("{}")
    monkeypatch.setattr(M, "KAGGLE_MODELS", tmp_path / "models")
    assert M.resolve_model_path({"kaggle_handle": handle}) == str(attached)

    # 2) elsewhere (Colab) -> kagglehub.model_download(handle) for that exact version
    calls = []
    fake = types.SimpleNamespace(model_download=lambda h: calls.append(h) or "/cache/qwen")
    monkeypatch.setitem(sys.modules, "kagglehub", fake)
    monkeypatch.setattr(M, "KAGGLE_MODELS", tmp_path / "nowhere")
    mcfg = {"kaggle_handle": handle}
    assert M.resolve_model_path(mcfg) == "/cache/qwen" and calls == [handle]
    assert M.resolve_model_path(mcfg) == "/cache/qwen" and calls == [handle], "second call must reuse the cached path"

    # 3) no handle -> HF id with revision
    assert M.resolve_model_path({"model_id": "Qwen/Qwen3-Embedding-8B"}) == "Qwen/Qwen3-Embedding-8B"
    assert M._hf_kwargs({"model_id": "x", "revision": "abc"}) == {"revision": "abc"}
    assert M._hf_kwargs({"kaggle_handle": handle}) == {}


def _fake_model_dir(d: Path, truncate: bool = False) -> Path:
    import json as _json
    import struct

    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text("{}")
    (d / "tokenizer.json").write_text("{}")
    hdr = _json.dumps({"w": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}).encode()
    data = struct.pack("<Q", len(hdr)) + hdr + b"\0" * 16
    (d / "model-00001-of-00001.safetensors").write_bytes(data[:-4] if truncate else data)
    (d / "model.safetensors.index.json").write_text(_json.dumps({"weight_map": {"w": "model-00001-of-00001.safetensors"}}))
    return d


def test_model_dir_complete_detects_truncation(tmp_path):
    import ntl.qwen.model as M

    assert M.model_dir_complete(_fake_model_dir(tmp_path / "ok"))
    assert not M.model_dir_complete(_fake_model_dir(tmp_path / "cut", truncate=True))
    assert not M.model_dir_complete(tmp_path / "missing")


def test_resolve_uses_complete_cache_when_kagglehub_fails(tmp_path, monkeypatch):
    """Kaggle's Qwen3-Embedding-8B copy has a vocab.json that never downloads; complete weights must still be used."""
    import sys
    import types

    import ntl.qwen.model as M

    handle = "qwen-lm/qwen-3-embedding/transformers/8b/1"
    monkeypatch.setenv("KAGGLEHUB_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(M, "KAGGLE_MODELS", tmp_path / "nowhere")
    cache = M.kagglehub_cache_dir(handle)

    def failing_download(h):  # the download writes the weights, then fails on vocab.json
        _fake_model_dir(cache)
        raise RuntimeError("1994")

    monkeypatch.setitem(sys.modules, "kagglehub", types.SimpleNamespace(model_download=failing_download))
    assert M.resolve_model_path({"kaggle_handle": handle}) == str(cache)
    # next process: the complete cache is used directly, without calling kagglehub at all
    monkeypatch.setitem(sys.modules, "kagglehub", types.SimpleNamespace(model_download=lambda h: 1 / 0))
    assert M.resolve_model_path({"kaggle_handle": handle}) == str(cache)

    # weights truncated -> the original error must surface
    import shutil
    shutil.rmtree(cache)
    monkeypatch.setitem(sys.modules, "kagglehub", types.SimpleNamespace(
        model_download=lambda h: (_fake_model_dir(cache, truncate=True), (_ for _ in ()).throw(RuntimeError("1994")))))
    with pytest.raises(RuntimeError, match="1994"):
        M.resolve_model_path({"kaggle_handle": handle})


def test_smoke_script_tiny(tmp_path):
    spec = importlib.util.spec_from_file_location("qwen_smoke_test", REPO / "scripts" / "qwen_smoke_test.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--tiny", "--wandb-mode", "disabled", "--steps", "3", "--out-dir", str(tmp_path)]) == 0
