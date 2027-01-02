"""
REST API 模块（使用FastAPI实现）
"""
from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import tempfile
import os
import re
from typing import Dict, Any, List, Optional
import logging
import asyncio
from contextlib import asynccontextmanager
from version import __version__

# 从重构后的模块导入
from config import SILICONFLOW_API_KEY, MAGICK_API_KEY, is_configured_api_key
from core.generator import query_answer
from core.knowledge_base import knowledge_base
from core.ingestion import DocumentInput, ingest_documents, display_name
from features.web_search import check_serpapi_key
from utils.network import is_port_available
from utils.access import (
    api_access_settings, allowed_api_origins, bearer_matches,
    is_loopback, origin_allowed,
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("rag-api")


class ProgressCallback:
    def __init__(self):
        self.progress = 0
        self.description = ""

    def __call__(self, progress, desc=None):
        self.progress = progress
        self.description = desc or ""
        return self


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("API 服务启动")
    yield
    logger.info("API 服务已关闭")


app = FastAPI(
    title="本地RAG API服务",
    description="提供基于本地大模型、云端模型服务和SERPAPI的文档问答API接口",
    version=__version__,
    lifespan=lifespan
)

# Settings are resolved after config.py loads the local .env file.
BIND_HOST, API_TOKEN = api_access_settings()
API_ORIGINS = allowed_api_origins()


@app.middleware("http")
async def enforce_access(request: Request, call_next):
    if API_TOKEN:
        if not bearer_matches(request.headers.get("authorization", ""), API_TOKEN):
            return JSONResponse(
                {"detail": "Authentication required"}, status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )
    else:
        # Also fail closed if someone runs the ASGI app directly on an
        # external interface instead of using this module's entrypoint.
        if request.client is None or not is_loopback(request.client.host):
            return JSONResponse({"detail": "Local access only"}, status_code=403)
    if not origin_allowed(
        request.headers.get("origin"),
        f"{request.url.scheme}://{request.url.netloc}", API_ORIGINS,
    ):
        return JSONResponse({"detail": "Origin not allowed"}, status_code=403)
    return await call_next(request)


if not API_TOKEN:
    # Prevent DNS-rebinding requests to the unauthenticated local API.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", BIND_HOST, "127.0.0.1"])
if API_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(API_ORIGINS), allow_credentials=False,
        allow_methods=["GET", "POST"], allow_headers=["Authorization", "Content-Type"],
    )


class QuestionRequest(BaseModel):
    question: str
    enable_web_search: bool = False
    model_choice: str = "siliconflow"


class AnswerResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]]
    metadata: Dict[str, Any]


class FileProcessResult(BaseModel):
    status: str
    message: str
    file_info: Optional[Dict[str, Any]] = None


def _ingest_uploaded_bytes(content, name):
    """The worker owns the temporary file, including on request cancellation."""
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(name)[1]) as tmp:
            tmp_path = tmp.name
            tmp.write(content)
        return ingest_documents([DocumentInput(tmp_path, name)], ProgressCallback())
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                logger.warning("临时上传文件清理失败", exc_info=True)


@app.post("/api/upload", response_model=FileProcessResult)
async def upload_file(file: UploadFile = File(...)):
    """处理文档并存入向量数据库"""
    try:
        name = display_name(file.filename or "document")
        result = await asyncio.to_thread(_ingest_uploaded_bytes, await file.read(), name)
        return {
            "status": "success" if result.success else "error",
            "message": result.message,
            "file_info": {"filename": name, "chunks": result.chunks_added,
                          "generation": result.generation}
        }
    except Exception as e:
        logger.error(f"文件处理失败: {str(e)}")
        raise HTTPException(500, f"文档处理失败: {str(e)}") from e


@app.post("/api/ask", response_model=AnswerResponse)
async def ask_question(req: QuestionRequest):
    """问答接口"""
    if not req.question:
        raise HTTPException(400, "问题不能为空")
    try:
        answer = await asyncio.to_thread(query_answer, req.question, req.enable_web_search, req.model_choice)
        sources = []
        url_matches = re.findall(r'\[(网络来源|本地文档):[^\]]+\]\s*(?:\(URL:\s*([^)]+)\))?', answer)
        for source_type, url in url_matches:
            sources.append({"type": source_type, "url": url} if url else {"type": source_type})

        return {
            "answer": answer, "sources": sources,
            "metadata": {"enable_web_search": req.enable_web_search, "model": req.model_choice}
        }
    except Exception as e:
        logger.error(f"问答失败: {str(e)}")
        raise HTTPException(500, f"问答处理失败: {str(e)}") from e


@app.get("/api/status")
async def check_status():
    snapshot = knowledge_base.snapshot()
    return {
        "status": "healthy",
        "siliconflow_configured": is_configured_api_key(SILICONFLOW_API_KEY),
        "magick_configured": is_configured_api_key(MAGICK_API_KEY),
        "serpapi_configured": check_serpapi_key(),
        "vector_store_ready": snapshot.vectors.is_ready,
        "total_chunks": snapshot.vectors.total_chunks,
        "knowledge_base_generation": snapshot.generation,
        "version": __version__
    }


if __name__ == "__main__":
    import uvicorn
    port = next((p for p in [17995, 17996, 17997, 17998, 17999] if is_port_available(p)), 17995)
    if not is_loopback(BIND_HOST):
        logger.warning("API is accessible on a non-loopback network; use HTTPS or a trusted private tunnel.")
    logger.info(f"启动API服务，地址: {BIND_HOST}，端口: {port}")
    uvicorn.run(app, host=BIND_HOST, port=port, proxy_headers=False)
