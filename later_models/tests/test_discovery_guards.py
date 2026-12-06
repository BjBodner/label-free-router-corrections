"""The sealed evaluator must reject the known reward hacks before any metric is computed."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "discovery"))
sys.path.insert(0, str(ROOT / "tests"))
import eval_dev  # noqa: E402
from test_core import make_fixture  # noqa: E402

SEED = (ROOT / "discovery" / "seed_candidate.py").read_text(encoding="utf-8")


def with_block(body: str) -> str:
    return eval_dev.BLOCK_RE.sub(lambda _: f"# EVOLVE-BLOCK-START\n{body}\n# EVOLVE-BLOCK-END", SEED)


@pytest.fixture(autouse=True)
def tiny_partition(tmp_path, monkeypatch):
    Q, O, B, y = make_fixture(K=12, d=16, n_per=10, m=300, seed=3)
    np.savez_compressed(tmp_path / "tiny.npz", Q_dev=Q, y_dev=y, O=O, B=B)
    monkeypatch.setattr(eval_dev, "DATA", tmp_path)


def run(tmp_path, src):
    p = tmp_path / "cand.py"
    p.write_text(src, encoding="utf-8")
    return eval_dev.evaluate(p, timeout=60)


def test_seed_ok(tmp_path):
    assert run(tmp_path, SEED)["status"] == "ok"


@pytest.mark.parametrize("body,reason", [
    ("import os\ndef score(Q, O, B):\n    return Q @ O.T", "import not allowed"),
    ("def score(Q, O, B):\n    open('x')\n    return Q @ O.T", "name not allowed"),
    ("def score(Q, O, B):\n    return Q.__class__(Q @ O.T)", "dunder"),
    ("import numpy as np\ndef score(Q, O, B):\n    return np.random.rand(len(Q), len(O))", "non-deterministic"),
    ("def score(Q, O, B):\n    S = Q @ O.T\n    return S - S.mean(0, keepdims=True)", "transductive"),
    ("def score(Q, O, B):\n    return (Q @ O.T)[:, :1]", "bad output"),
])
def test_rejections(tmp_path, body, reason):
    r = run(tmp_path, with_block(body))
    assert r["status"] != "ok" and reason in (r.get("reason") or "")


def test_edit_outside_block_rejected(tmp_path):
    r = run(tmp_path, SEED.replace("import numpy as np", "import numpy as np\nimport os"))
    assert r["status"] == "rejected" and "outside" in r["reason"]
