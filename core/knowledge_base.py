"""Publish dense, sparse and metadata indexes together as one corpus generation."""
from contextlib import contextmanager
from dataclasses import dataclass
from threading import RLock

from core.bm25_index import BM25IndexManager, BM25Snapshot
from core.vector_store import VectorStore, VectorSnapshot


@dataclass(frozen=True)
class KnowledgeSnapshot:
    generation: int
    vectors: VectorSnapshot
    sparse: BM25Snapshot
    file_names: tuple = ()


class KnowledgeBase:
    """Process-local store; writers serialize, readers retain one immutable snapshot.

    A failed build never publishes. A successful upload replaces the whole corpus.
    The write lock is not acquired by queries, including multi-round retrieval.
    """

    def __init__(self):
        self._current = KnowledgeSnapshot(0, VectorSnapshot(), BM25Snapshot())
        self._write_lock = RLock()

    def snapshot(self):
        return self._current

    @contextmanager
    def writer(self):
        """Serialize entire ingestion transactions, including extraction/embedding."""
        with self._write_lock:
            yield

    def replace(self, chunks, ids, metadata, embeddings, file_names=()):
        with self._write_lock:
            if not len(chunks):
                raise ValueError("没有可用文本块，保留原知识库")
            # Both indexes are private until construction of BOTH succeeds.
            dense = VectorStore()
            sparse = BM25IndexManager()
            dense.build_index(chunks, ids, metadata, embeddings)
            sparse.build_index(chunks, ids)
            dense_state, sparse_state = dense.snapshot(), sparse.snapshot()
            if (dense_state.total_chunks != len(chunks) or sparse_state.total_chunks != len(chunks)
                    or sparse_state.bm25_index is None):
                raise ValueError("知识库索引数量不一致")
            candidate = KnowledgeSnapshot(
                self._current.generation + 1, dense_state, sparse_state, tuple(file_names)
            )
            self._current = candidate
            return candidate


knowledge_base = KnowledgeBase()
