# Russian Learning Agentic RAG

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)
![RAG](https://img.shields.io/badge/Architecture-RAG-purple)

A CEFR-aware Russian language tutor that retrieves evidence from uploaded study
materials and uses an OpenRouter chat model to explain grammar and vocabulary.
The project combines BM25, local multilingual embeddings, reciprocal-rank
fusion, optional cross-encoder reranking, and source citations.

## Features

- Streamlit chat interface for Russian and English questions
- CEFR level selection from A1 through C2
- PDF, DOCX, TXT, Markdown, CSV, JSON, HTML, and HTM document loading
- Local multilingual embeddings with `intfloat/multilingual-e5-base`
- Dense retrieval, BM25 retrieval, or RRF hybrid retrieval
- Optional local cross-encoder reranking
- Chunk metadata, source tracking, and citation snippets
- Free-only OpenRouter model enforcement
- Dependency-free baseline evaluation proxies for retrieval coverage and
  answer-groundedness

## Architecture

```mermaid
flowchart LR
    U[User question / uploaded files] --> L[Loader and text cleaner]
    L --> S[Recursive chunk splitter]
    S --> E[Multilingual embedding model]
    S --> B[BM25 index]
    E --> V[In-memory vector index]
    B --> H[Reciprocal rank fusion]
    V --> H
    H --> R[Optional cross-encoder reranker]
    R --> C[Context and citations]
    C --> G[OpenRouter chat API]
    G --> A[CEFR-aware Streamlit answer]
```

### Project structure

```text
Russian_RAG/
├── app.py                  # Streamlit application
├── config.py               # Environment-backed settings
├── rag/
│   ├── pipeline.py         # End-to-end RAG orchestration
│   ├── loader.py           # File loading
│   ├── splitter.py         # Text chunking
│   ├── embeddings.py       # Hugging Face sentence embeddings
│   ├── bm25.py             # Lexical retrieval
│   ├── retriever.py        # Dense/BM25/RRF retrieval
│   ├── reranker.py         # Optional cross-encoder reranking
│   ├── generator.py        # OpenRouter HTTP client
│   ├── prompts.py          # CEFR tutor prompts
│   └── citation.py         # Source citation construction
├── vectordb/
│   └── vectordb.py         # NumPy vector index
├── evaluation/
│   └── deep_eval.py        # Dependency-free evaluation proxies
├── test/
│   └── test_pipeline.py    # Focused unit tests
├── .env.example
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.10 or newer
- Network access for the OpenRouter API and Hugging Face model downloads
- An OpenRouter API key

The first embedding or reranker run downloads model files. Model artifacts are
not included in this repository.

## Installation

From the project root on Windows PowerShell:

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Alternatively, use an existing virtual environment:

```powershell
python -m pip install -r requirements.txt
```

## Configuration

Streamlit TOML Secrets are the primary configuration source. For local
development, put the existing flat configuration keys in
`.streamlit/secrets.toml`. On Streamlit Community Cloud, add the same keys in
the app's **Settings → Secrets**. TOML values take precedence over process
environment variables. A local `.env` remains an optional compatibility
fallback; it is not required.

The `.streamlit/secrets.toml` file is ignored by Git. Never commit API
credentials. Supported keys include:

| TOML key | Default | Purpose |
|---|---|---|
| `OPENROUTER_API_KEY` | empty | Required API credential |
| `OPENROUTER_MODEL` | `google/gemma-3-27b-it:free` | Primary free model |
| `OPENROUTER_FALLBACK_MODEL` | `qwen/qwen3-4b:free` | Free fallback model |
| `OPENROUTER_BASE_URL` | `https://openrouter.ai/api/v1` | OpenRouter API endpoint |
| `OPENROUTER_HTTP_REFERER` | empty | Optional OpenRouter attribution header |
| `OPENROUTER_APP_TITLE` | `Russian Learning RAG` | Optional app title header |
| `EMBEDDING_MODEL` | `intfloat/multilingual-e5-base` | Hugging Face embedding model |
| `RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3` | Hugging Face reranker model |
| `CHUNK_SIZE` | `900` | Maximum characters per chunk |
| `CHUNK_OVERLAP` | `150` | Characters reused between chunks |
| `TOP_K` | `5` | Default number of retrieved chunks |
| `RRF_K` | `60` | Reciprocal-rank-fusion constant |
| `SIMILARITY_THRESHOLD` | `0.0` | Minimum dense similarity score |
| `USE_HYBRID_RETRIEVER` | `true` | Enable combined BM25/dense retrieval |
| `USE_BM25` | `true` | Enable BM25 within hybrid retrieval |
| `USE_VECTOR_DB` | `true` | Enable dense retrieval |
| `USE_RERANKER` | `true` | Enable cross-encoder reranking |
| `INDEX_DIR` | `data/index` | Reserved index location |

Configured chat models must end with `:free`. The client does not silently
fall back to a paid model.

## Run the application

```powershell
python -m streamlit run app.py
```

Open the local URL shown by Streamlit, choose a CEFR level, optionally upload
study materials in the sidebar, and enter a question in Russian or English.

## Python usage

```python
from langchain_core.documents import Document
from rag.pipeline import RAGPipeline

pipeline = RAGPipeline()
pipeline.add_documents([
    Document(
        page_content="The Russian word дом means house.",
        metadata={"source": "lesson.txt", "document_id": "lesson-1"},
    )
])

result = pipeline.process_query("Explain дом", cefr_level="A1")
print(result["answer"])

for citation in result["citations"]:
    print(citation.source, citation.page, citation.snippet)
```

`RAGPipeline` initializes local embedding models and reranking resources. A
network connection may be required for the initial model download.

## Evaluation

Run the test suite:

```powershell
python -m pytest -q
```

`DeepEval` is a lightweight, dependency-free baseline that reports:

- `retrieval_query_coverage`: fraction of longer query terms present in retrieved evidence
- `answer_groundedness_proxy`: fraction of longer answer terms present in evidence

These are lexical proxies, not semantic retrieval or human-answer quality
metrics. No benchmark dataset or externally measured performance results are
included in this repository.

## Data and privacy

- Uploaded files are processed into an in-memory index for the Streamlit session.
- The application does not ship a dataset or a private document corpus.
- User text is sent to the configured OpenRouter model for answer generation.
- API credentials are read only from the local `.env` file or environment.
- `.env`, model caches, vector indexes, and generated Python caches are ignored
  by Git.

Do not upload confidential documents unless they are appropriate for the
selected provider and deployment context.

## Limitations

- Retrieval state is in memory unless an application-specific index workflow is
  implemented.
- The default reranker requires downloading model weights and may require
  additional memory.
- Free OpenRouter models may be unavailable or rate-limited.
- DuckDuckGo support exists as a standalone search helper and is not currently
  inserted into the RAG answer workflow.
- Baseline evaluation does not measure factual correctness or Russian-language
  fluency semantically.
- Conversation memory is not implemented; each question is handled independently.

## Future improvements

- Persist and version the vector index
- Add source filtering and duplicate-document controls to the UI
- Integrate web evidence through an explicit consent and citation flow
- Add retrieval and answer benchmarks with a documented dataset
- Add multilingual semantic evaluation
- Add deployment configuration for a managed hosting environment

## Author

Portfolio project: Russian Learning Agentic RAG.

## License

A license has not been selected. Add a license file before public GitHub
publication if you intend to allow reuse.
