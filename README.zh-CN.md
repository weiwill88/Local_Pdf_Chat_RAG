<div align="center">

# Local PDF Chat RAG

一个透明、可运行的 Python RAG 学习与参考实现

[English](README.md) | 简体中文

[![CI](https://github.com/weiwill88/Local_Pdf_Chat_RAG/actions/workflows/ci.yml/badge.svg)](https://github.com/weiwill88/Local_Pdf_Chat_RAG/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Release](https://img.shields.io/github/v/release/weiwill88/Local_Pdf_Chat_RAG)](https://github.com/weiwill88/Local_Pdf_Chat_RAG/releases)
[![Stars](https://img.shields.io/github/stars/weiwill88/Local_Pdf_Chat_RAG?style=social)](https://github.com/weiwill88/Local_Pdf_Chat_RAG/stargazers)

</div>

Local PDF Chat RAG 面向希望理解检索增强生成完整链路的开发者。项目把文档解析、文本分块、向量化、FAISS、BM25、混合检索、重排序和回答生成拆成可以单独阅读、测试和替换的模块，并提供 Gradio 界面和 FastAPI 接口。

> 本仓库是教学与实验用途的参考实现，不是开箱即用的生产级知识库服务。用于真实业务前，请补充身份鉴权、租户隔离、持久化、评测、安全审计和部署治理。

![Local PDF Chat RAG 当前界面](images/demo-current.png)

## 使用与维护情况

截至 **2026-08-31** 的仓库快照：

| 指标 | 可核验数据 |
| --- | --- |
| 项目采用 | [951 Stars](https://github.com/weiwill88/Local_Pdf_Chat_RAG/stargazers)、[179 Forks](https://github.com/weiwill88/Local_Pdf_Chat_RAG/forks) |
| 近期 GitHub 流量 | 最近 14 天（截至 2026-08-30）有 105 位独立访客、78 位独立克隆者 |
| 发布记录 | [已发布 2 个版本](https://github.com/weiwill88/Local_Pdf_Chat_RAG/releases)，当前版本为 [`v2.1.0`](https://github.com/weiwill88/Local_Pdf_Chat_RAG/releases/tag/v2.1.0) |
| 维护频率 | [最近 90 天有 5 个提交](https://github.com/weiwill88/Local_Pdf_Chat_RAG/commits/main/)，最近一次 `main` 更新为 2026-08-16 |
| 持续集成 | [最近一次 `main` CI 已通过](https://github.com/weiwill88/Local_Pdf_Chat_RAG/actions/workflows/ci.yml)，Pull Request 会执行源码编译和无密钥测试 |
| Issue 与 PR 处理 | [38 个 Issue 已关闭](https://github.com/weiwill88/Local_Pdf_Chat_RAG/issues?q=is%3Aissue+state%3Aclosed)、[0 个待处理](https://github.com/weiwill88/Local_Pdf_Chat_RAG/issues?q=is%3Aissue+state%3Aopen)；[9 个 PR 已合并](https://github.com/weiwill88/Local_Pdf_Chat_RAG/pulls?q=is%3Apr+is%3Amerged)、[1 个正在 Review](https://github.com/weiwill88/Local_Pdf_Chat_RAG/pulls?q=is%3Apr+state%3Aopen) |

近期维护工作包括 Review 并合并[外部贡献者提交的检索修复](https://github.com/weiwill88/Local_Pdf_Chat_RAG/pull/55)、发布双语文档、增加无密钥测试和 GitHub Actions CI、采用 MIT License，以及建立非公开安全问题报告流程。

Stars、Forks 和流量均为注明日期的 GitHub 快照。流量与克隆数据反映仓库关注度，不代表已经核验的安装用户或生产部署。当前状态请以仓库、[Actions](https://github.com/weiwill88/Local_Pdf_Chat_RAG/actions) 和 [Releases](https://github.com/weiwill88/Local_Pdf_Chat_RAG/releases) 页面为准。

## 项目特点

- **链路透明**：核心步骤按 RAG 执行顺序拆分，便于学习和调试。
- **混合检索**：结合 FAISS 向量检索和 BM25 关键词检索。
- **可选重排序**：支持 CrossEncoder 或基于模型的相关性评分。
- **多模型后端**：支持本地 Ollama、SiliconFlow 以及 OpenAI-compatible API。
- **多种文档格式**：支持 PDF、TXT、Markdown、DOCX、XLS/XLSX 和 PPTX。
- **双入口**：提供 Gradio Web UI 和 FastAPI REST API。
- **可验证维护**：包含自动化测试、GitHub Actions CI、贡献指南和安全报告流程。

## RAG 流程

```mermaid
flowchart LR
    A[文档] --> B[解析]
    B --> C[文本分块]
    C --> D[向量化]
    D --> E[FAISS]
    C --> F[BM25]
    E --> G[混合检索]
    F --> G
    G --> H[重排序]
    H --> I[上下文构建]
    I --> J[LLM 生成]
    J --> K[回答与来源]
```

## 快速开始

### 1. 创建环境

```bash
git clone https://github.com/weiwill88/Local_Pdf_Chat_RAG.git
cd Local_Pdf_Chat_RAG

python3.10 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. 配置一个模型后端

```bash
cp example.env .env
```

编辑 `.env`，至少完成下面一种配置：

- 设置 `SILICONFLOW_API_KEY`；
- 设置 `MAGICK_API_KEY`、服务地址和模型名称；
- 本地启动 Ollama，并拉取 `.env` 中配置的模型。

密钥只保存在本地 `.env` 中。请勿提交真实密钥；示例配置中的 `Your_...` 占位符不会被识别为有效密钥。

### 3. 启动 Web UI

```bash
python rag_demo.py
```

应用默认尝试 `http://127.0.0.1:17995`，端口被占用时会依次尝试 17996–17999。

### 4. 启动 REST API

```bash
python api_router.py
```

主要接口：

- `GET /api/status`：运行状态与后端配置状态；
- `POST /api/upload`：上传并处理文档；
- `POST /api/ask`：基于已处理文档提问。

### 本机与网络访问

两个入口默认只监听 IPv4 回环地址 `127.0.0.1`，本机使用无需认证。
请勿通过端口转发或反向代理暴露未认证的本机服务。

确需局域网或服务器访问时，在本地 `.env` 显式配置：

- `RAG_BIND_HOST`：IPv4 地址，例如 `0.0.0.0` 表示监听所有网卡。
- REST API：配置独立的 `RAG_API_TOKEN`（至少 32 个 ASCII 字符且无空白），
  每次请求携带 `Authorization: Bearer <你的令牌>`。
- Gradio UI：同时配置 `RAG_UI_USERNAME` 和 `RAG_UI_PASSWORD`（密码至少 12 个字符），
  使用该账户登录。禁止 Gradio 公共分享。
- REST API 默认拒绝跨源浏览器请求。如果有独立的可信前端，通过
  `RAG_API_ALLOWED_ORIGINS` 配置逗号分隔的准确 HTTP(S) Origin（不支持通配符）。

非回环监听必须配置对应的认证，否则启动失败。远程访问请使用 HTTPS 配合
受控反向代理或私有隧道；明文 HTTP 不能保护传输中的凭据。本项目为单操作员、
共享文档索引的参考实现，并非多租户服务；已认证用户仍可替换和查询同一索引，
不要开放给不可信用户。修改配置后重启服务。

## 项目结构

```text
├── config.py                  # 环境变量、模型与 RAG 参数
├── rag_demo.py                # Gradio Web UI
├── api_router.py              # FastAPI 接口
├── core/
│   ├── document_loader.py     # 文档解析
│   ├── text_splitter.py       # 文本分块
│   ├── embeddings.py          # 向量化
│   ├── vector_store.py        # FAISS 索引
│   ├── bm25_index.py          # BM25 索引
│   ├── knowledge_base.py      # 一致性知识库快照
│   ├── ingestion.py           # 事务化文档入库
│   ├── retriever.py           # 混合与递归检索
│   ├── reranker.py            # 结果重排序
│   └── generator.py           # 上下文和回答生成
├── features/                  # 联网搜索、冲突检测等扩展能力
├── tests/                     # 无外部密钥的自动化测试
└── .github/                   # CI、Issue 与 PR 模板
```

## 测试

```bash
pip install -r requirements-dev.txt
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest
```

当前测试覆盖：

- 配置和默认后端选择；
- TXT、Markdown 和不支持格式的文档加载行为；
- BM25 与混合检索合并，以及 FAISS 重建后的文档映射正确性；
- 知识库整体替换、失败上传保留旧库、异常向量拒绝、多轮查询固定同一快照版本；
- 未配置 API Key 时不发起外部请求并返回明确错误。

所有 Pull Request 都会通过 GitHub Actions 执行源码编译和测试。

## 知识库更新机制

每次成功上传都会整体替换当前内存知识库。FAISS、BM25、文档元数据和展示名称全部构建并检查成功后才发布新版本。任一文件解析、向量化或索引构建失败，整批不提交，原知识库仍可查询。正在执行的问答固定读取一个快照版本，后续新问答才使用新版本。上传事务由写锁串行执行（按获得锁的顺序），查询不因构建而阻塞。REST 状态接口的 `knowledge_base_generation` 和上传响应的 `file_info.generation` 可查看知识库版本。

应用共享 `core.knowledge_base.knowledge_base`；`VectorStore` 和 `BM25IndexManager` 仍可独立用于学习和测试，不再分别维护应用级全局可变索引。

## 配置说明

完整示例见 [`example.env`](example.env)。常用变量包括：

| 变量 | 作用 |
| --- | --- |
| `SILICONFLOW_API_KEY` | SiliconFlow API 密钥 |
| `SILICONFLOW_MODEL_NAME` | SiliconFlow 模型 ID |
| `MAGICK_API_KEY` | OpenAI-compatible 服务密钥 |
| `MAGICK_API_URL` | 服务 base URL 或完整 Chat Completions URL |
| `MAGICK_MODEL_NAME` | 服务端模型 ID |
| `OLLAMA_MODEL_NAME` | 本地 Ollama 模型名称 |
| `SERPAPI_KEY` | 可选联网搜索密钥 |
| `RERANK_METHOD` | `cross_encoder` 或 `llm` |

## 已知边界

- PDF 采用文本层提取，不包含通用 OCR；扫描件需要先做 OCR。
- Excel 与 PPT 的解析以文本提取为主，不保留完整视觉布局。
- 索引当前保存在进程内存中，服务重启后需要重新处理文档。快照切换期间新旧两代索引和构建临时数据可能同时占用内存，直到现有读取结束；这不是分布式或多租户知识库。
- 首次使用向量或重排序模型时可能需要下载模型文件。
- 联网搜索和云端模型会把相应查询发送到第三方服务，请先确认数据边界。

## 参与贡献

欢迎提交可复现的 Bug、文档改进和聚焦的功能 Pull Request。开始前请阅读 [`CONTRIBUTING.md`](CONTRIBUTING.md) 和 [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md)。

安全问题请不要创建公开 Issue，具体流程见 [`SECURITY.md`](SECURITY.md)。

## 版本与维护

- 变更记录：[`CHANGELOG.md`](CHANGELOG.md)
- 已发布版本：[GitHub Releases](https://github.com/weiwill88/Local_Pdf_Chat_RAG/releases)
- 当前维护者：[Will Wei](https://github.com/weiwill88)

## 许可证

本项目采用 [MIT License](LICENSE)。
