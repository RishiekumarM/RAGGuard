"""tests/unit/test_vectorstore.py — Unit tests for VectorStore."""
import tempfile
import numpy as np
import pytest
from ragguard.core.vectorstore import VectorStore


@pytest.fixture
def store(tmp_path):
    return VectorStore(str(tmp_path / "test_store"))


def _fake_embeddings(n: int, dim: int = 384) -> np.ndarray:
    rng = np.random.default_rng(42)
    return rng.random((n, dim)).astype("float32")


def test_not_built_initially(store):
    assert not store.is_built
    assert store.doc_count == 0


def test_build_and_is_built(store):
    embs = _fake_embeddings(5)
    metas = [{"text": f"chunk {i}", "doc_name": "test.txt"} for i in range(5)]
    store.build(embs, metas)
    assert store.is_built
    assert store.doc_count == 5


def test_build_mismatch_raises(store):
    embs = _fake_embeddings(5)
    metas = [{"text": "x"}]  # only 1 metadata for 5 embeddings
    with pytest.raises(ValueError):
        store.build(embs, metas)


def test_load_after_build(tmp_path):
    store1 = VectorStore(str(tmp_path / "store"))
    embs = _fake_embeddings(3)
    metas = [{"text": f"t{i}", "doc_name": "d.txt"} for i in range(3)]
    store1.build(embs, metas)

    store2 = VectorStore(str(tmp_path / "store"))
    store2.load()
    assert store2.doc_count == 3


def test_query_returns_results(store):
    embs = _fake_embeddings(10)
    metas = [{"text": f"chunk {i}", "doc_name": "d.txt"} for i in range(10)]
    store.build(embs, metas)
    query = _fake_embeddings(1)
    results = store.query(query, top_k=3)
    assert len(results) == 3
    assert "text" in results[0]
    assert "score" in results[0]


def test_query_without_load_raises(store):
    with pytest.raises(RuntimeError):
        store.query(_fake_embeddings(1))


def test_delete(store):
    embs = _fake_embeddings(3)
    metas = [{"text": f"t{i}", "doc_name": "d.txt"} for i in range(3)]
    store.build(embs, metas)
    store.delete()
    assert not store.is_built
    assert store.doc_count == 0
