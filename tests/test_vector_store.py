import numpy as np
import pytest

from core.vector_store import VectorStore
from core.knowledge_base import KnowledgeSnapshot
from core.bm25_index import BM25Snapshot


def test_rebuild_replaces_vector_document_mapping():
    store = VectorStore()
    store.build_index(
        ["old one", "old two", "old three"],
        ["old1", "old2", "old3"],
        [{"source": "old.pdf"}] * 3,
        np.array([[10, 0], [20, 0], [30, 0]], dtype=np.float32),
    )

    new_meta = [{"source": "new.pdf", "page": 1}, {"source": "new.pdf", "page": 2}]
    store.build_index(
        ["new far", "new near"],
        ["new1", "new2"],
        new_meta,
        np.array([[100, 0], [1, 0]], dtype=np.float32),
    )

    assert store.total_chunks == 2
    assert store.search(np.array([[0, 0]], dtype=np.float32), k=3) == (
        ["new near", "new far"], ["new2", "new1"], [new_meta[1], new_meta[0]],
    )
    assert store.id_order == ["new1", "new2"]
    assert set(store.contents_map) == set(store.metadatas_map) == {"new1", "new2"}


def test_empty_rebuild_drops_previous_document_mapping():
    store = VectorStore()
    store.build_index(["old"], ["old"], [{}], np.ones((1, 2), dtype=np.float32))
    store.build_index([], [], [], np.empty((0, 2), dtype=np.float32))

    assert not store.is_ready
    assert store.total_chunks == 0
    assert store.search(np.zeros((1, 2), dtype=np.float32)) == ([], [], [])
    assert store.id_order == []
    assert store.contents_map == store.metadatas_map == {}


@pytest.mark.parametrize(
    "ids, metadata, embeddings",
    [
        ([], [{}], np.ones((1, 2), dtype=np.float32)),
        (["new"], [], np.ones((1, 2), dtype=np.float32)),
        (["new"], [{}], np.ones((2, 2), dtype=np.float32)),
        (["new"], [{}], np.ones(2, dtype=np.float32)),
        (["new"], [{}], np.empty((1, 0), dtype=np.float32)),
    ],
)
def test_misaligned_rebuild_retains_previous_index(ids, metadata, embeddings):
    store = VectorStore()
    store.build_index(["old"], ["old"], [{"source": "old.pdf"}],
                      np.zeros((1, 2), dtype=np.float32))

    with pytest.raises(ValueError):
        store.build_index(["new"], ids, metadata, embeddings)

    assert store.total_chunks == 1
    assert store.id_order == ["old"]
    assert store.search(np.zeros((1, 2), dtype=np.float32)) == (
        ["old"], ["old"], [{"source": "old.pdf"}],
    )


def test_duplicate_chunk_ids_rejected():
    store = VectorStore()
    with pytest.raises(ValueError, match="ID"):
        store.build_index(
            ["one", "two"], ["same", "same"], [{}, {}],
            np.array([[0, 0], [100, 100]], dtype=np.float32),
        )
    assert not store.is_ready
    assert store.id_order == []


def test_failed_faiss_add_retains_previous_mapping():
    store = VectorStore()
    store.build_index(["old"], ["same"], [{"source": "old.pdf"}],
                      np.zeros((1, 2), dtype=np.float32))

    with pytest.raises(ValueError):
        store.build_index(["new"], ["same"], [{"source": "new.pdf"}],
                          np.array([["invalid", "invalid"]]))

    assert store.total_chunks == 1
    assert store.id_order == ["same"]
    assert store.search(np.zeros((1, 2), dtype=np.float32)) == (
        ["old"], ["same"], [{"source": "old.pdf"}],
    )


def test_recursive_retrieval_uses_rebuilt_index(monkeypatch):
    import core.retriever as retriever

    store = VectorStore()
    store.build_index(["old context"], ["old"], [{"source": "old.pdf"}],
                      np.zeros((1, 2), dtype=np.float32))
    store.build_index(["new context"], ["new"], [{"source": "new.pdf"}],
                      np.zeros((1, 2), dtype=np.float32))

    snapshot = KnowledgeSnapshot(1, store.snapshot(), BM25Snapshot())
    monkeypatch.setattr(retriever, "encode_query",
                        lambda query: np.zeros((1, 2), dtype=np.float32))
    monkeypatch.setattr(
        retriever, "rerank_results",
        lambda query, docs, ids, metadata, top_k: [
            (doc_id, {"content": doc, "metadata": meta, "score": 1.0})
            for doc_id, doc, meta in zip(ids, docs, metadata)
        ],
    )

    assert retriever.recursive_retrieval("question", max_iterations=1, snapshot=snapshot) == (
        ["new context"], ["new"], [{"source": "new.pdf"}],
    )
