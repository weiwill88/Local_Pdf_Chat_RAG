"""Exercise the real upload and query entrypoints with synthetic PDFs and no models."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

import api_router
import core.generator as generator
import core.ingestion as ingestion
import core.retriever as retriever
import rag_demo
from core.bm25_index import BM25IndexManager
from core.knowledge_base import KnowledgeBase


def tiny_pdf(text):
    """Self-contained text-layer PDF fixture, no external generation library."""
    stream = f"BT /F1 12 Tf 30 50 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 100] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
    ]
    data, offsets = b"%PDF-1.4\n", [0]
    for i, obj in enumerate(objects, 1):
        offsets.append(len(data))
        data += f"{i} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(data)
    data += f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode()
    data += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets[1:])
    return data + f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()


@pytest.fixture
def store(monkeypatch):
    kb = KnowledgeBase()
    for module in (ingestion, api_router, generator, retriever, rag_demo):
        monkeypatch.setattr(module, "knowledge_base", kb)
    monkeypatch.setattr(ingestion, "encode_texts", lambda texts, **kw: np.zeros((len(texts), 2), dtype=np.float32))
    monkeypatch.setattr(retriever, "encode_query", lambda _: np.zeros((1, 2), dtype=np.float32))
    monkeypatch.setattr(retriever, "rerank_results", lambda q, docs, ids, meta, top_k: [
        (i, {"content": d, "metadata": m, "score": 1.0}) for i, d, m in zip(ids, docs, meta)
    ])
    monkeypatch.setattr(generator, "call_llm_simple", lambda *a: "不需要进一步查询")
    # Return the actual context seen by the model, not a simulated answer to a real document.
    monkeypatch.setattr(generator, "call_cloud_api", lambda prompt, *a, **kw: prompt)
    return kb


def test_rest_pdf_replacement_and_rollbacks(store, monkeypatch):
    parsed = []
    extract = ingestion.extract_text

    def remember(path):
        parsed.append(path)
        return extract(path)

    monkeypatch.setattr(ingestion, "extract_text", remember)

    async def run():
        transport = httpx.ASGITransport(app=api_router.app, client=("127.0.0.1", 12345))
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:17995") as client:
            async def upload(name, body):
                return (await client.post("/api/upload", files={"file": (name, body, "application/pdf")})).json()

            async def ask():
                return (await client.post("/api/ask", json={"question": "value"})).json()["answer"]

            for name, marker, generation in [("A.pdf", "SYNTHETIC_A_VALUE", 1), ("B.pdf", "SYNTHETIC_B_VALUE", 2)]:
                result = await upload(name, tiny_pdf(marker))
                assert result["status"] == "success" and result["file_info"]["chunks"] == 1
                assert result["file_info"]["generation"] == generation
                reply = await ask()
                assert marker in reply and f"[本地文档: {name}]" in reply
                status = (await client.get("/api/status")).json()
                assert status["vector_store_ready"] and status["total_chunks"] == 1
                assert status["knowledge_base_generation"] == generation
            old = store.snapshot()

            # A filename or parse-success message containing 成功 must not mean a committed upload.
            invalid = await upload("成功.pdf", b"not a PDF")
            assert invalid["status"] == "error" and invalid["file_info"]["chunks"] == 0
            assert store.snapshot() is old

            def fail(*args, **kwargs):
                raise RuntimeError("synthetic embedding failure")

            monkeypatch.setattr(ingestion, "encode_texts", fail)
            failed = await upload("C.pdf", tiny_pdf("SYNTHETIC_C_VALUE"))
            assert failed["status"] == "error" and failed["file_info"]["generation"] == 2
            assert store.snapshot() is old

            monkeypatch.setattr(ingestion, "encode_texts", lambda texts, **kw: np.array([[np.nan, 0]]))
            failed = await upload("D.pdf", tiny_pdf("SYNTHETIC_D_VALUE"))
            assert failed["status"] == "error" and store.snapshot() is old

            monkeypatch.setattr(ingestion, "encode_texts", lambda texts, **kw: np.zeros((len(texts), 2), dtype=np.float32))
            monkeypatch.setattr(BM25IndexManager, "build_index", fail)
            failed = await upload("E.pdf", tiny_pdf("SYNTHETIC_E_VALUE"))
            assert failed["status"] == "error" and store.snapshot() is old
            reply = await ask()
            assert "SYNTHETIC_B_VALUE" in reply and "[本地文档: B.pdf]" in reply
            assert all(f"SYNTHETIC_{other}_VALUE" not in reply for other in "ACDE")
            assert old.sparse.raw_corpus == ["SYNTHETIC_B_VALUE"]
            assert all(not Path(path).exists() for path in parsed)

    asyncio.run(run())


def test_gradio_batch_failure_and_session_chunk_details(store, tmp_path):
    a, b, bad = (tmp_path / filename for filename in ("A.pdf", "B.pdf", "broken.pdf"))
    a.write_bytes(tiny_pdf("A document"))
    b.write_bytes(tiny_pdf("B document"))
    bad.write_bytes(b"broken")
    progress = lambda *args, **kwargs: None
    message, files = rag_demo.process_multiple_files([a], progress)
    assert "总计成功处理" in message and files == ["📄 A.pdf"]
    old = store.snapshot()
    table_a, status_a, details_a = rag_demo.get_document_chunks(progress)
    assert table_a[0][0] == "A.pdf" and "版本 1" in status_a
    message, files = rag_demo.process_multiple_files([b, bad], progress)
    assert "未提交" in message and files == ["📄 A.pdf"] and store.snapshot() is old
    message, files = rag_demo.process_multiple_files([b], progress)
    assert "总计成功处理" in message and files == ["📄 B.pdf"]
    table_b, status_b, details_b = rag_demo.get_document_chunks(progress)
    assert table_b[0][0] == "B.pdf" and "版本 2" in status_b
    evt = SimpleNamespace(index=(0, 0))
    assert "A document" in rag_demo.show_chunk_details(details_a, evt)
    assert "B document" in rag_demo.show_chunk_details(details_b, evt)


def test_uploads_serialize_writers_without_blocking_readers(store, monkeypatch, tmp_path):
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("A document")
    b.write_text("B document")
    first_entered, release, second_started, second_parsed = Event(), Event(), Event(), Event()
    extract = ingestion.extract_text

    def encoding(texts, **kwargs):
        if texts == ["A document"]:
            first_entered.set()
            assert release.wait(5)
        return np.zeros((len(texts), 2), dtype=np.float32)

    def parsing(path):
        if Path(path) == b:
            second_parsed.set()
        return extract(path)

    monkeypatch.setattr(ingestion, "encode_texts", encoding)
    monkeypatch.setattr(ingestion, "extract_text", parsing)

    def do_second():
        second_started.set()
        return ingestion.ingest_documents([ingestion.DocumentInput(str(b), b.name)])

    with ThreadPoolExecutor(3) as pool:
        first = pool.submit(ingestion.ingest_documents, [ingestion.DocumentInput(str(a), a.name)])
        try:
            assert first_entered.wait(5)
            second = pool.submit(do_second)
            assert second_started.wait(5)
            assert pool.submit(store.snapshot).result(timeout=2).generation == 0
            assert not second_parsed.wait(0.1)
        finally:
            release.set()
        assert first.result(5).generation == 1
        assert second.result(5).generation == 2
    assert store.snapshot().file_names == ("b.txt",)
