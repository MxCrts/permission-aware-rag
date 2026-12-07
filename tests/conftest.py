from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from parag.config import Settings
from parag.index import HybridIndex
from parag.pipeline import Assistant
from parag.text import tokenize

ROOT = Path(__file__).resolve().parents[1]


class HashEmbedder:
    """Deterministic bag-of-words embedder for unit tests on synthetic corpora (no model download)."""

    model_name = "hash-embedder"

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in tokenize(t):
                out[i, int(hashlib.md5(tok.encode()).hexdigest(), 16) % 64] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


def write_doc(folder: Path, name: str, meta: dict, body: str) -> None:
    lines = ["---"] + [f"{k}: {json.dumps(v)}" for k, v in meta.items()] + ["---", body]
    (folder / name).write_text("\n".join(lines), encoding="utf-8")


@pytest.fixture(scope="session")
def settings(tmp_path_factory) -> Settings:
    # Real corpus, but the index cache goes to a temp dir so tests never touch data/index.
    return replace(Settings(), index_dir=tmp_path_factory.mktemp("index"), log_path=tmp_path_factory.mktemp("logs") / "r.jsonl")


@pytest.fixture(scope="session")
def index(settings) -> HybridIndex:
    return HybridIndex.load_or_build(settings)


@pytest.fixture(scope="session")
def assistant(settings, index) -> Assistant:
    return Assistant(settings, index=index, log_path=None)


@pytest.fixture()
def tmp_directory(tmp_path) -> Path:
    path = tmp_path / "directory.json"
    shutil.copy(ROOT / "data" / "directory.json", path)
    return path
