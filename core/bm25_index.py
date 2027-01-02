"""
BM25 稀疏检索索引 —— 基于关键词的传统检索

学习要点：
- BM25 (Best Matching 25) 是经典的信息检索算法
- 与向量语义检索互补：语义检索擅长理解意图，BM25 擅长精确关键词匹配
- 中文需要先分词（jieba），英文可直接按空格分
- 两者混合使用（Hybrid Search）可以显著提升检索效果
"""

import logging
from dataclasses import dataclass
import numpy as np
import jieba
from rank_bm25 import BM25Okapi


@dataclass(frozen=True)
class BM25Snapshot:
    """Read-only sparse index, IDs and document text from one generation."""
    bm25_index: BM25Okapi | None = None
    _ids: tuple = ()
    _documents: tuple = ()
    _tokens: tuple = ()

    @property
    def total_chunks(self):
        return len(self._documents)

    @property
    def raw_corpus(self):
        return list(self._documents)

    @property
    def doc_mapping(self):
        return dict(enumerate(self._ids))

    @property
    def tokenized_corpus(self):
        return [list(tokens) for tokens in self._tokens]

    def search(self, query, top_k=5):
        if self.bm25_index is None or top_k <= 0:
            return []
        scores = self.bm25_index.get_scores(list(jieba.cut(query)))
        top_indices = np.argsort(scores)[-top_k:][::-1]
        return [
            {"id": self._ids[idx], "score": float(scores[idx]), "content": self._documents[idx]}
            for idx in top_indices if scores[idx] > 0
        ]


class BM25IndexManager:
    """Standalone sparse store; failed builds never mutate the preceding state."""

    def __init__(self):
        self._snapshot = BM25Snapshot()

    def snapshot(self):
        return self._snapshot

    def build_index(self, documents, doc_ids):
        docs, ids = tuple(documents), tuple(doc_ids)
        if len(docs) != len(ids) or len(set(ids)) != len(ids):
            raise ValueError("BM25 文档与唯一 ID 数量必须一致")
        tokens = tuple(tuple(jieba.cut(doc)) for doc in docs)
        index = BM25Okapi(tokens) if docs else None
        self._snapshot = BM25Snapshot(index, ids, docs, tokens)
        logging.info(f"BM25 索引构建完成，共索引 {len(docs)} 个文档")
        return True

    @property
    def bm25_index(self):
        return self._snapshot.bm25_index

    @property
    def raw_corpus(self):
        return self._snapshot.raw_corpus

    @property
    def doc_mapping(self):
        return self._snapshot.doc_mapping

    @property
    def tokenized_corpus(self):
        return self._snapshot.tokenized_corpus

    def search(self, query, top_k=5):
        return self._snapshot.search(query, top_k)

    def clear(self):
        self._snapshot = BM25Snapshot()
