"""Regression checks for in-flight readers, atomic corpus publication and vector validity."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np
import pytest

import core.retriever as retriever
from core.bm25_index import BM25IndexManager
from core.knowledge_base import KnowledgeBase
from core.vector_store import VectorStore


def corpus(store, label):
    texts = [f"{label} alpha", f"{label} beta", f"{label} gamma"]
    ids = [f"{label}-{i}" for i in range(3)]
    metadata = [{"source": f"{label}.pdf", "page": i + 1} for i in range(3)]
    vectors = np.array([[0, 0], [10, 0], [30, 0]], dtype=np.float32)
    return store.replace(texts, ids, metadata, vectors, [f"{label}.pdf"])


def test_direct_faiss_search_pins_snapshot_during_rebuild(monkeypatch):
    store = VectorStore()
    store.build_index(["A near", "A far"], ["a0", "a1"], [{"source": "A.pdf"}] * 2,
                      np.array([[0, 0], [100, 0]], dtype=np.float32))
    old = store.snapshot()
    search = old.index.search
    ready, resume = Event(), Event()

    def pause(query, k):
        rows = search(query, k)
        ready.set()
        assert resume.wait(5)
        return rows

    monkeypatch.setattr(old.index, "search", pause)
    q = np.zeros((1, 2), dtype=np.float32)
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(store.search, q, 2)
        try:
            assert ready.wait(5)
            store.build_index(["B far", "B near"], ["b0", "b1"], [{"source": "B.pdf"}] * 2,
                              np.array([[100, 0], [0, 0]], dtype=np.float32))
        finally:
            resume.set()
        assert pending.result(timeout=5) == (["A near", "A far"], ["a0", "a1"], [{"source": "A.pdf"}] * 2)
    assert store.search(q, 2)[1] == ["b1", "b0"]
    store.clear()
    assert not store.is_ready and old.is_ready
    assert old.search(q, 2)[1] == ["a0", "a1"]


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, 1e300, 1 + 2j])
def test_invalid_vectors_rejected_without_publication(value):
    store = VectorStore()
    store.build_index(["A"], ["a"], [{"source": "A.pdf"}], np.zeros((1, 2), dtype=np.float32))
    old = store.snapshot()
    with pytest.raises(ValueError):
        store.build_index(["B"], ["b"], [{"source": "B.pdf"}], np.array([[value, 0]]))
    assert store.snapshot() is old
    assert store.search(np.zeros((1, 2), dtype=np.float32), 1)[1] == ["a"]
    assert store.search(np.array([[value, 0]]), 1) == ([], [], [])


def test_snapshot_metadata_is_not_aliased_to_input_or_results():
    store = VectorStore()
    data = [{"source": "A.pdf", "nested": {"page": 1}}]
    store.build_index(["A"], ["a"], data, np.zeros((1, 2), dtype=np.float32))
    data[0]["nested"]["page"] = 7
    result = store.search(np.zeros((1, 2), dtype=np.float32), 1)[2]
    result[0]["nested"]["page"] = 9
    assert store.snapshot().metadata_for("a")["nested"]["page"] == 1


def test_failed_sparse_build_preserves_both_indexes_and_generation(monkeypatch):
    store = KnowledgeBase()
    old = corpus(store, "A")

    def fail(*args):
        raise RuntimeError("synthetic BM25 build failure")

    monkeypatch.setattr(BM25IndexManager, "build_index", fail)
    with pytest.raises(RuntimeError, match="BM25"):
        corpus(store, "B")
    assert store.snapshot() is old and old.generation == 1
    assert old.vectors.search(np.zeros((1, 2), dtype=np.float32), 1)[1] == ["A-0"]
    assert old.sparse.search("beta", 1)[0]["id"] == "A-1"


def _identity_rerank(query, docs, ids, meta, top_k):
    return [(i, {"content": d, "metadata": m, "score": 1.0}) for i, d, m in zip(ids, docs, meta)]


def test_recursive_query_pins_dense_sparse_and_metadata_across_rounds(monkeypatch):
    store = KnowledgeBase()
    old = corpus(store, "A")
    monkeypatch.setattr(retriever, "knowledge_base", store)
    monkeypatch.setattr(retriever, "RETRIEVAL_TOP_K", 1)
    monkeypatch.setattr(retriever, "encode_query", lambda q: np.array([[0 if q == "alpha" else 10, 0]], dtype=np.float32))
    monkeypatch.setattr(retriever, "rerank_results", _identity_rerank)
    ready, resume = Event(), Event()

    def refine(prompt, model_choice):
        ready.set()
        assert resume.wait(5)
        return "beta"

    monkeypatch.setattr("core.generator.call_llm_simple", refine)
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(retriever.recursive_retrieval, "alpha", 2)
        try:
            assert ready.wait(5)
            new = corpus(store, "B")
            assert new.generation == old.generation + 1
        finally:
            resume.set()
        docs, ids, metadata = pending.result(timeout=5)
    assert docs == ["A alpha", "A beta"]
    assert ids == ["A-0", "A-1"]
    assert [m["source"] for m in metadata] == ["A.pdf"] * 2
    assert retriever.recursive_retrieval("beta", 1)[1:] == (["B-1"], [{"source": "B.pdf", "page": 2}])
    # Force sparse-only results from the retained old generation; metadata must also be old.
    monkeypatch.setattr(retriever, "encode_query", lambda q: np.array([[np.nan, 0]], dtype=np.float32))
    assert retriever.recursive_retrieval("beta", 1, snapshot=old) == (
        ["A beta"], ["A-1"], [{"source": "A.pdf", "page": 2}]
    )


def test_readers_do_not_wait_for_writer_or_see_partial_state(monkeypatch):
    store = KnowledgeBase()
    old = corpus(store, "A")
    build = BM25IndexManager.build_index
    entered, release = Event(), Event()

    def paused(self, *args):
        entered.set()
        assert release.wait(5)
        return build(self, *args)

    monkeypatch.setattr(BM25IndexManager, "build_index", paused)
    with ThreadPoolExecutor(2) as pool:
        writer = pool.submit(corpus, store, "B")
        try:
            assert entered.wait(5)
            reader = pool.submit(store.snapshot)
            assert reader.result(timeout=2) is old
        finally:
            release.set()
        new = writer.result(timeout=5)
    assert store.snapshot() is new
    assert old.vectors.metadata_for("A-0")["source"] == "A.pdf"
    assert new.sparse.search("beta", 1)[0]["id"] == "B-1"


@pytest.mark.parametrize("streaming", [False, True])
def test_answer_entrypoint_pins_snapshot_before_retrieval(monkeypatch, streaming):
    import core.generator as generator

    store = KnowledgeBase()
    old = corpus(store, "A")
    monkeypatch.setattr(generator, "knowledge_base", store)
    monkeypatch.setattr(retriever, "knowledge_base", store)
    monkeypatch.setattr(retriever, "encode_query", lambda q: np.zeros((1, 2), dtype=np.float32))
    monkeypatch.setattr(retriever, "rerank_results", _identity_rerank)
    original = generator.recursive_retrieval
    monkeypatch.setattr(generator, "call_llm_simple", lambda *a: "不需要进一步查询")
    monkeypatch.setattr(generator, "call_cloud_api", lambda prompt, *args, **kwargs: prompt)

    def switch(*args, **kwargs):
        assert kwargs["snapshot"] is old
        corpus(store, "B")
        return original(*args, **kwargs)

    monkeypatch.setattr(generator, "recursive_retrieval", switch)
    if streaming:
        answer, status = list(generator.stream_answer("alpha"))[-1]
        assert status == "完成!"
    else:
        answer = generator.query_answer("alpha")
    assert "[本地文档: A.pdf]" in answer and "[本地文档: B.pdf]" not in answer
    assert store.snapshot().generation == 2
