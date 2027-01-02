"""Transactional document ingestion shared by Gradio and REST."""
import logging
import os
from dataclasses import dataclass
from uuid import uuid4

from core.document_loader import extract_text
from core.embeddings import encode_texts
from core.knowledge_base import knowledge_base
from core.text_splitter import split_text


@dataclass(frozen=True)
class DocumentInput:
    path: str
    display_name: str


@dataclass(frozen=True)
class IngestionResult:
    success: bool
    message: str
    chunks_added: int
    file_names: tuple
    generation: int


def display_name(filename):
    """Strip client-supplied directory components; never cite temporary paths."""
    return os.path.basename(str(filename).replace("\\", "/")) or "document"


def _progress(progress, value, desc):
    if progress is not None:
        try:
            progress(value, desc=desc)
        except Exception:
            logging.warning("进度回调失败，继续处理文档", exc_info=True)


def ingest_documents(files, progress=None, *, store=None):
    """All-or-nothing replacement: any failed file/build preserves the prior corpus."""
    store = knowledge_base if store is None else store
    with store.writer():
        old = store.snapshot()
        if not files:
            return IngestionResult(False, "请选择要上传的文件；原知识库保持不变。", 0,
                                   old.file_names, old.generation)
        results, chunks, ids, metadata, names = [], [], [], [], []
        failed = False
        try:
            _progress(progress, 0.1, "准备新知识库（原知识库仍可用）...")
            for i, item in enumerate(files, 1):
                name = display_name(item.display_name)
                _progress(progress, 0.1 + 0.6 * (i - 1) / len(files), f"处理文件 {i}/{len(files)}: {name}")
                try:
                    text = extract_text(item.path)
                    if not text or not text.strip():
                        raise ValueError("文档内容为空或无法提取文本")
                    parts = split_text(text)
                    if not parts:
                        raise ValueError("没有可用文本块")
                    doc_id = f"doc_{uuid4().hex}"
                    chunks.extend(parts)
                    ids.extend(f"{doc_id}_chunk_{j}" for j in range(len(parts)))
                    metadata.extend({"source": name, "doc_id": doc_id} for _ in parts)
                    names.append(name)
                    results.append(f"✅ {name}: 已解析 {len(parts)} 个文本块")
                except Exception as exc:
                    logging.error("处理文件 %s 时出错: %s", name, exc)
                    results.append(f"❌ {name}: 处理失败 - {exc}")
                    failed = True
            if failed or not chunks:
                results.append("本次上传未提交：原知识库保持不变。")
                return IngestionResult(False, "\n".join(results), 0, old.file_names, old.generation)

            _progress(progress, 0.8, "生成文本嵌入...")
            embeddings = encode_texts(chunks, show_progress=True)
            _progress(progress, 0.9, "构建并校验 FAISS 与 BM25 索引...")
            new = store.replace(chunks, ids, metadata, embeddings, file_names=names)
            _progress(progress, 1.0, "完成!")
            results.append(f"总计成功处理 {len(names)} 个文件，{len(chunks)} 个文本块（版本 {new.generation}）")
            return IngestionResult(True, "\n".join(results), len(chunks), new.file_names, new.generation)
        except Exception as exc:
            logging.error("构建知识库失败: %s", exc)
            return IngestionResult(False, f"处理过程出错: {exc}\n本次上传未提交：原知识库保持不变。",
                                   0, old.file_names, old.generation)
