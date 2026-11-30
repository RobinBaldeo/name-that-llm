"""Committed notebooks must be clean: the repo is public.

No outputs (they can contain paths, usernames, tokens printed by accident), no execution counts,
nothing that looks like a credential, and none of the actual secret values from the local .env.
"""

import json
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted(p for p in REPO.rglob("*.ipynb") if not any(part in {".venv", "spec", "wandb", "artifacts"} for part in p.parts))

SECRET_PATTERNS = [
    r"hf_[A-Za-z0-9]{20,}",                                                  # Hugging Face token
    r"sk-[A-Za-z0-9_-]{20,}",                                                # OpenAI-style key
    r"AIza[0-9A-Za-z_-]{30,}",                                               # Google API key
    r"(?i)(api[_-]?key|token|secret|password|kaggle_key)\s*[=:]\s*['\"][^'\"]{8,}['\"]",  # hard-coded assignment
    r"\b[0-9a-f]{32}\b",                                                     # Kaggle API key shape
    r"[A-Za-z0-9_-]{60,}",                                                   # long opaque token (e.g. W&B key)
]


def _env_values() -> list[str]:
    env = REPO / ".env"
    if not env.exists():
        return []
    vals = []
    for line in env.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            v = line.split("=", 1)[1].strip().strip("'\"")
            if len(v) >= 8:
                vals.append(v)
    return vals


def test_notebooks_found():
    assert NOTEBOOKS, "expected at least notebooks/colab_setup.ipynb"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.relative_to(REPO).as_posix())
def test_notebook_has_no_outputs(path):
    nb = json.loads(path.read_text(encoding="utf-8"))
    dirty = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code" and (c.get("outputs") or c.get("execution_count"))]
    assert not dirty, f"cells {dirty} have outputs/execution counts: Edit -> Clear all outputs before committing"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.relative_to(REPO).as_posix())
def test_notebook_has_no_secrets(path):
    text = path.read_text(encoding="utf-8")
    for pat in SECRET_PATTERNS:
        m = re.search(pat, text)
        assert not m, f"secret-looking string matching {pat!r} in {path.name}: {m.group(0)[:12]}..."
    for v in _env_values():
        assert v not in text, f"a value from .env appears in {path.name}"
