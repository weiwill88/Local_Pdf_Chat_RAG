<div align="center">

# Local PDF Chat RAG

A transparent, runnable Python implementation for learning and inspecting RAG

English | [简体中文](README.zh-CN.md)

[![CI](https://github.com/weiwill88/Local_Pdf_Chat_RAG/actions/workflows/ci.yml/badge.svg)](https://github.com/weiwill88/Local_Pdf_Chat_RAG/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Release](https://img.shields.io/github/v/release/weiwill88/Local_Pdf_Chat_RAG)](https://github.com/weiwill88/Local_Pdf_Chat_RAG/releases)
[![Stars](https://img.shields.io/github/stars/weiwill88/Local_Pdf_Chat_RAG?style=social)](https://github.com/weiwill88/Local_Pdf_Chat_RAG/stargazers)

</div>

Local PDF Chat RAG is an educational and reference implementation for developers who want to inspect the complete retrieval-augmented generation pipeline. Document loading, chunking, embeddings, FAISS, BM25, hybrid retrieval, reranking, and answer generation are split into readable and replaceable modules. The repository includes both a Gradio UI and a FastAPI interface.

> This repository is intended for learning and experimentation. It is not a production-ready knowledge-base service. Add authentication, tenant isolation, persistence, evaluation, security controls, and deployment governance before using it with real business data.

![Current Local PDF Chat RAG interface](images/demo-current.png)

## Usage and maintenance

Repository snapshot as of **2026-08-31**:

| Signal | Verifiable snapshot |
| --- | --- |
| Adoption | [951 stars](https://github.com/weiwill88/Local_Pdf_Chat_RAG/stargazers) and [179 forks](https://github.com/weiwill88/Local_Pdf_Chat_RAG/forks) |
| Recent GitHub traffic | 105 unique visitors and 78 unique cloners in the latest 14-day window, through 2026-08-30 |
| Release history | [2 published releases](https://github.com/weiwill88/Local_Pdf_Chat_RAG/releases); current version: [`v2.1.0`](https://github.com/weiwill88/Local_Pdf_Chat_RAG/releases/tag/v2.1.0) |
| Maintenance activity | [5 commits in the last 90 days](https://github.com/weiwill88/Local_Pdf_Chat_RAG/commits/main/), with the latest `main` update on 2026-08-16 |
| Continuous integration | [Latest `main` CI run passed](https://github.com/weiwill88/Local_Pdf_Chat_RAG/actions/workflows/ci.yml); source compilation and credential-free tests run on pull requests |
| Issue and PR handling | [38 issues closed](https://github.com/weiwill88/Local_Pdf_Chat_RAG/issues?q=is%3Aissue+state%3Aclosed) and [0 open](https://github.com/weiwill88/Local_Pdf_Chat_RAG/issues?q=is%3Aissue+state%3Aopen); [9 pull requests merged](https://github.com/weiwill88/Local_Pdf_Chat_RAG/pulls?q=is%3Apr+is%3Amerged) and [1 under review](https://github.com/weiwill88/Local_Pdf_Chat_RAG/pulls?q=is%3Apr+state%3Aopen) |

Recent maintenance includes reviewing and merging an [external retrieval fix](https://github.com/weiwill88/Local_Pdf_Chat_RAG/pull/55), publishing bilingual documentation, adding credential-free tests and GitHub Actions CI, adopting the MIT license, and documenting a private security-reporting process.

Stars, forks, and traffic are dated GitHub snapshots. Traffic and clone counts indicate repository interest, not verified installations or production deployments. See the repository, [Actions](https://github.com/weiwill88/Local_Pdf_Chat_RAG/actions), and [Releases](https://github.com/weiwill88/Local_Pdf_Chat_RAG/releases) for the current state.

## Why this project

- **Inspectable pipeline**: core modules follow the order in which a RAG request is processed.
- **Hybrid retrieval**: combines FAISS dense retrieval with BM25 keyword retrieval.
- **Optional reranking**: supports a CrossEncoder or model-based relevance scoring.
- **Multiple model backends**: local Ollama, SiliconFlow, and OpenAI-compatible APIs.
- **Document support**: PDF, TXT, Markdown, DOCX, XLS/XLSX, and PPTX.
- **Two interfaces**: a Gradio web application and a FastAPI REST API.
- **Verifiable maintenance**: automated tests, GitHub Actions CI, contribution guidance, and a security-reporting process.

## RAG pipeline

```mermaid
flowchart LR
    A[Documents] --> B[Parsing]
    B --> C[Chunking]
    C --> D[Embeddings]
    D --> E[FAISS]
    C --> F[BM25]
    E --> G[Hybrid retrieval]
    F --> G
    G --> H[Reranking]
    H --> I[Context building]
    I --> J[LLM generation]
    J --> K[Answer and sources]
```

## Quick start

### 1. Create an environment

```bash
git clone https://github.com/weiwill88/Local_Pdf_Chat_RAG.git
cd Local_Pdf_Chat_RAG

python3.10 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Configure one model backend

```bash
cp example.env .env
```

Edit `.env` and choose at least one option:

- set `SILICONFLOW_API_KEY`;
- set `MAGICK_API_KEY`, its endpoint, and model name; or
- start Ollama locally and pull the model configured in `.env`.

Keep real credentials in your local `.env` file. Values beginning with `Your_` are treated as placeholders and are not valid credentials.

### 3. Start the web UI

```bash
python rag_demo.py
```

The application first tries `http://127.0.0.1:17995`, then ports 17996–17999 if needed.

### 4. Start the REST API

```bash
python api_router.py
```

Main endpoints:

- `GET /api/status`: runtime and provider configuration status;
- `POST /api/upload`: upload and process a document;
- `POST /api/ask`: ask a question against processed documents.

### Local and network access

Both entrypoints bind to the IPv4 loopback address (`127.0.0.1`) by default.
Local use does not require credentials. Do not forward these ports or expose the
unauthenticated local service through a reverse proxy.

For intentional LAN/server use, configure the following in your local `.env`:

- `RAG_BIND_HOST`: an IPv4 address, e.g. `0.0.0.0` to listen on all interfaces.
- REST API: set a unique `RAG_API_TOKEN` (at least 32 ASCII characters, no whitespace).
  Send `Authorization: Bearer <your-token>` with every request.
- Gradio UI: set both `RAG_UI_USERNAME` and `RAG_UI_PASSWORD` (at least 12 characters).
  Sign in with these credentials. Public Gradio sharing is disabled.
- The REST API does not allow cross-origin browser requests by default. For a
  trusted separate frontend, set `RAG_API_ALLOWED_ORIGINS` to comma-separated,
  exact HTTP(S) origins (no wildcard).

The services refuse to start with a non-loopback address unless the relevant
credentials are configured. Use HTTPS through a trusted, access-controlled proxy
or a private tunnel for remote access; plain HTTP does not protect credentials
in transit. This is a shared, single-operator document index, not a multi-tenant
service; authenticated users can still replace and query the shared index. Do
not expose it to untrusted users. Restart after changing settings.

## Repository layout

```text
├── config.py                  # Environment, model, and RAG settings
├── rag_demo.py                # Gradio web UI
├── api_router.py              # FastAPI interface
├── core/
│   ├── document_loader.py     # Document extraction
│   ├── text_splitter.py       # Text chunking
│   ├── embeddings.py          # Embeddings
│   ├── vector_store.py        # FAISS index
│   ├── bm25_index.py          # BM25 index
│   ├── knowledge_base.py      # Consistent corpus snapshot
│   ├── ingestion.py           # Transactional document ingestion
│   ├── retriever.py           # Hybrid and recursive retrieval
│   ├── reranker.py            # Result reranking
│   └── generator.py           # Context and answer generation
├── features/                  # Web search and optional extensions
├── tests/                     # Tests that require no external credentials
└── .github/                   # CI, issue forms, and pull request template
```

## Tests

```bash
pip install -r requirements-dev.txt
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest
```

The current suite covers:

- configuration and default backend selection;
- TXT, Markdown, and unsupported-file loading behavior;
- BM25 and hybrid-result merging, including FAISS rebuilds that preserve correct document mappings;
- atomic corpus replacement, failed uploads preserving the previous corpus, non-finite embedding rejection, and in-flight multi-round retrieval pinned to one generation;
- clean, network-free failure when an API key is missing.

GitHub Actions compiles the Python sources and runs the test suite for every pull request.

## Knowledge base updates

Each successful upload replaces the current in-memory knowledge base. Both the FAISS and BM25 indexes, document metadata and display names are built and validated before publication. If any file, embedding or index build fails, the whole batch is rejected and the previous knowledge base remains searchable. An in-flight question uses one corpus generation for all retrieval rounds; later questions see the newly published generation. Uploads are serialized (the next writer to acquire the lock builds next); queries are not blocked by index construction. The REST status endpoint exposes `knowledge_base_generation` and upload `file_info.generation` identifies the retained/published generation.

The application shares `core.knowledge_base.knowledge_base`; `VectorStore` and `BM25IndexManager` remain standalone classes for learning and testing rather than independently mutable application globals.

## Configuration

See [`example.env`](example.env) for the complete example. Common variables include:

| Variable | Purpose |
| --- | --- |
| `SILICONFLOW_API_KEY` | SiliconFlow API credential |
| `SILICONFLOW_MODEL_NAME` | SiliconFlow model ID |
| `MAGICK_API_KEY` | OpenAI-compatible provider credential |
| `MAGICK_API_URL` | Provider base URL or full Chat Completions URL |
| `MAGICK_MODEL_NAME` | Provider model ID |
| `OLLAMA_MODEL_NAME` | Local Ollama model name |
| `SERPAPI_KEY` | Optional web-search credential |
| `RERANK_METHOD` | `cross_encoder` or `llm` |

## Known limitations

- PDF extraction reads the text layer and does not provide general-purpose OCR.
- Excel and PowerPoint extraction focuses on text rather than visual layout.
- The index is currently in process memory and must be rebuilt after restart. Snapshot replacement can temporarily retain both generations, plus construction memory, until existing readers finish. It is not a distributed or multi-tenant store.
- Embedding and reranking models may be downloaded on first use.
- Cloud model and web-search requests send the relevant query to third-party services; review your data boundary first.

## Contributing

Reproducible bug reports, documentation improvements, and focused pull requests are welcome. Read [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) before contributing.

Do not open a public issue for a vulnerability. Follow [`SECURITY.md`](SECURITY.md) instead.

## Releases and maintenance

- Changelog: [`CHANGELOG.md`](CHANGELOG.md)
- Releases: [GitHub Releases](https://github.com/weiwill88/Local_Pdf_Chat_RAG/releases)
- Maintainer: [Will Wei](https://github.com/weiwill88)

## License

Released under the [MIT License](LICENSE).
