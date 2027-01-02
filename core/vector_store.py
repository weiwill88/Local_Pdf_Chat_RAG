"""
向量存储 —— FAISS 向量索引管理

学习要点：
- FAISS (Facebook AI Similarity Search) 是高效的向量相似度检索库
- IndexFlatL2: 暴力搜索，精确但慢。适合小数据集（<1万）
- IndexIVFFlat: 倒排索引，先聚类再搜索。适合中等数据集
- IndexIVFPQ: 乘积量化，牺牲精度换效率。适合大数据集（>10万）
- 本项目根据向量数量自动选择最优索引类型
"""

import logging
from copy import deepcopy
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping
import numpy as np
from faiss import IndexFlatL2, IndexIVFFlat, IndexIVFPQ


class AutoFaissIndex:
    """
    自动选择 FAISS 索引类型的封装类

    根据数据量自动选择最优索引类型：
    - 小数据集（<1万）: FlatL2（精确搜索）
    - 中等数据集（1万-10万）: IVFFlat（近似搜索）
    - 大数据集（>10万）: IVFPQ（高效近似搜索）
    """

    def __init__(self, dimension=384):
        self.dimension = dimension
        self.index = None
        self.index_type = None
        self.nlist = None
        self.m = None
        self.nprobe = None
        self.small_dataset_threshold = 10_000
        self.medium_dataset_threshold = 100_000

    @property
    def ntotal(self):
        return self.index.ntotal if self.index else 0

    def select_index_type(self, num_vectors):
        """根据向量数量自动选择最优索引类型"""
        if num_vectors <= self.small_dataset_threshold:
            self.index_type = "FlatL2"
            self.index = IndexFlatL2(self.dimension)
            self.nprobe = 1
        elif num_vectors <= self.medium_dataset_threshold:
            self.index_type = "IVFFlat"
            self.nlist = min(100, int(np.sqrt(num_vectors)))
            quantizer = IndexFlatL2(self.dimension)
            self.index = IndexIVFFlat(quantizer, self.dimension, self.nlist)
            self.nprobe = min(10, max(1, int(self.nlist * 0.1)))
        else:
            self.index_type = "IVFPQ"
            self.nlist = min(256, int(np.sqrt(num_vectors)))
            self.m = min(8, self.dimension // 4)
            quantizer = IndexFlatL2(self.dimension)
            self.index = IndexIVFPQ(quantizer, self.dimension, self.nlist, self.m, 8)
            self.nprobe = min(32, max(1, int(self.nlist * 0.05)))

        # Set search parameters before publishing; readers never mutate the index.
        if self.index_type in ["IVFFlat", "IVFPQ"]:
            self.index.nprobe = self.nprobe

        logging.info(f"选择索引类型: {self.index_type}，向量数: {num_vectors}")
        return self.index_type

    def train(self, vectors):
        if self.index_type in ["IVFFlat", "IVFPQ"]:
            self.index.train(vectors)

    def add(self, vectors):
        if self.index_type in ["IVFFlat", "IVFPQ"] and not self.index.is_trained:
            self.train(vectors)
        self.index.add(vectors)

    def search(self, query_vectors, k=5):
        return self.index.search(query_vectors, k)

    def get_index_info(self):
        return {
            "index_type": self.index_type, "dimension": self.dimension,
            "nlist": self.nlist, "nprobe": self.nprobe, "size": self.ntotal
        }


def _finite_float32(vectors):
    """Validate the actual float32 values passed to FAISS, including overflow."""
    vectors = np.asarray(vectors)
    if vectors.ndim != 2 or vectors.shape[1] == 0 or vectors.dtype.kind not in "fiu":
        raise ValueError("embeddings 必须是列数大于零的二维实数数组")
    with np.errstate(over="ignore", invalid="ignore"):
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    if not np.isfinite(vectors).all():
        raise ValueError("embeddings 包含 NaN、Inf 或超出 float32 范围的数值")
    return vectors


@dataclass(frozen=True)
class VectorSnapshot:
    """One read-only FAISS generation and its corresponding document mappings.

    The FAISS object is built before publication and must never be mutated by readers.
    Document metadata is copied on entry/exit to prevent accidental mutation.
    """
    _index: AutoFaissIndex | None = None
    _ids: tuple = ()
    _contents: Mapping = field(default_factory=lambda: MappingProxyType({}))
    _metadata: Mapping = field(default_factory=lambda: MappingProxyType({}))

    @property
    def index(self):
        return self._index

    @property
    def id_order(self):
        return list(self._ids)

    @property
    def contents_map(self):
        return self._contents

    @property
    def metadatas_map(self):
        return deepcopy(dict(self._metadata))

    def metadata_for(self, chunk_id):
        return deepcopy(self._metadata.get(chunk_id, {}))

    @property
    def is_ready(self):
        return self.total_chunks > 0

    @property
    def total_chunks(self):
        return self._index.ntotal if self._index is not None else 0

    def search(self, query_embedding, k=10):
        if not self.is_ready:
            return [], [], []
        try:
            query = _finite_float32(query_embedding)
            if len(query) != 1 or query.shape[1] != self._index.dimension:
                raise ValueError("查询向量形状与索引不匹配")
            _, rows = self._index.search(query, k=k)
            docs, doc_ids, metadatas = [], [], []
            for row in rows[0]:
                if 0 <= row < len(self._ids):
                    chunk_id = self._ids[row]
                    docs.append(self._contents[chunk_id])
                    doc_ids.append(chunk_id)
                    metadatas.append(self.metadata_for(chunk_id))
            return docs, doc_ids, metadatas
        except Exception as e:
            logging.error(f"FAISS 检索错误: {str(e)}")
            return [], [], []


class VectorStore:
    """Standalone FAISS store. Build first, then replace a single snapshot reference."""

    def __init__(self):
        self._snapshot = VectorSnapshot()

    def snapshot(self):
        return self._snapshot

    def build_index(self, chunks, chunk_ids, metadatas, embeddings):
        """构建并替换 FAISS 索引；失败时保留已有索引和映射。"""
        embeddings = _finite_float32(embeddings)
        num_vectors = len(chunks)
        if not (num_vectors == len(chunk_ids) == len(metadatas) == embeddings.shape[0]):
            raise ValueError("文本片段、ID、元数据和向量的数量必须一致")
        if len(set(chunk_ids)) != num_vectors:
            raise ValueError("片段 ID 必须唯一")

        auto_index = AutoFaissIndex(dimension=embeddings.shape[1])
        auto_index.select_index_type(num_vectors)
        ids = tuple(chunk_ids)
        contents = MappingProxyType(dict(zip(ids, chunks)))
        metadata = MappingProxyType(deepcopy(dict(zip(ids, metadatas))))
        auto_index.add(embeddings)
        if auto_index.ntotal != num_vectors:
            raise ValueError("FAISS 索引大小与文档映射不一致")
        self._snapshot = VectorSnapshot(auto_index, ids, contents, metadata)
        logging.info(f"FAISS 索引构建完成，共 {num_vectors} 个文本块，类型: {auto_index.index_type}")

    # Keep the standalone class's public read interface; every search pins one state.
    @property
    def index(self):
        return self._snapshot.index

    @property
    def id_order(self):
        return self._snapshot.id_order

    @property
    def contents_map(self):
        return self._snapshot.contents_map

    @property
    def metadatas_map(self):
        return self._snapshot.metadatas_map

    @property
    def is_ready(self):
        return self._snapshot.is_ready

    @property
    def total_chunks(self):
        return self._snapshot.total_chunks

    def search(self, query_embedding, k=10):
        return self._snapshot.search(query_embedding, k)

    def clear(self):
        self._snapshot = VectorSnapshot()
        logging.info("向量存储已清空")
