# Russian Learning Agentic RAG

![Python](https://img.shields.io/badge/Python-3.10--3.13-blue)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)
![RAG](https://img.shields.io/badge/Architecture-RAG-purple)
![Agents](https://img.shields.io/badge/Agents-CrewAI%20%2B%20LangGraph-blue)

A CEFR-aware Russian language tutor that retrieves evidence from uploaded study
materials and uses an OpenRouter chat model to explain grammar and vocabulary.
The project combines BM25, local multilingual embeddings, reciprocal-rank
fusion, optional cross-encoder reranking, and source citations.

The Streamlit sidebar offers two independent execution engines. LangGraph runs
the typed-state workflow and specialist nodes in `graph/`; CrewAI builds its
own Agents, Tasks, and sequential Crews in `crewai_system/`. Neither engine
invokes or wraps the other. The selector creates only the chosen engine service.

## Features

- Streamlit chat interface for Russian and English questions
- Independent LangGraph workflow and CrewAI multi-agent execution paths
- CrewAI grammar, vocabulary, conversation, assessment, and coordinator agents
- CEFR level selection from A1 through C2
- PDF, DOCX, TXT, Markdown, CSV, JSON, HTML, and HTM document loading
- LangChain format-specific loaders for text, PDF, CSV, HTML, and DOCX
- Local multilingual embeddings with `intfloat/multilingual-e5-base`
- Dense retrieval, BM25 retrieval, or RRF hybrid retrieval
- Persistent Qdrant storage with local embedded and Qdrant Cloud connections
- Optional local cross-encoder reranking
- Chunk metadata, source tracking, and citation snippets
- Free-only OpenRouter model enforcement in the LangGraph generator
- Labeled embedding and Qdrant retrieval benchmarks
- Optional DeepEval RAG metrics and separate model-based judge reports

## Architecture

```mermaid
flowchart TD
    U[User question / audio transcript] --> S[Streamlit execution selector]
    S -->|LangGraph Workflows| LG[LangGraph StateGraph]
    LG --> LN[Orchestrator and specialist nodes]
    LN --> LR[Shared RAG and existing OpenRouter generator]
    S -->|CrewAI Multi-Agent System| CW[CrewAI service]
    CW --> CA[Coordinator and selected specialist Agents]
    CA --> CT[Assigned CrewAI Tasks and RAG tools]
    CT --> CC[Sequential Crew execution]
    LR --> O[Response and source UI]
    CC --> O
    RAG[Shared existing RAG / Qdrant] -. retrieval tools .-> CT
```

### Project structure

```text
Russian_RAG/
├── app.py                  # Streamlit application
├── config.py               # Environment-backed settings
├── graph/                  # LangGraph state, routing, and workflow
├── services/
│   ├── langgraph_service.py
│   ├── crewai_service.py
│   ├── execution_selector.py
│   ├── rag_service.py
│   ├── student_memory.py
│   └── whisper_service.py
├── crewai_system/
│   ├── agents.py           # Real CrewAI Agent instances
│   ├── tasks.py            # CrewAI task construction
│   ├── crews.py            # CrewAI Crew factory
│   ├── tools.py            # RAG and student-memory @tool functions
│   └── config.py           # CrewAI-specific LLM configuration
├── agents/                 # Plain LangGraph node implementations
├── rag/
│   ├── pipeline.py         # End-to-end RAG orchestration
│   ├── loader.py           # LangChain document loaders and source metadata
│   ├── splitter.py         # Text chunking
│   ├── embeddings.py       # Hugging Face sentence embeddings
│   ├── bm25.py             # Lexical retrieval
│   ├── retriever.py        # Dense/BM25/RRF retrieval
│   ├── reranker.py         # Optional cross-encoder reranking
│   ├── generator.py        # OpenRouter HTTP client
│   ├── prompts.py          # CEFR tutor prompts
│   └── citation.py         # Source citation construction
├── vectordb/
│   └── vectordb.py         # Qdrant collections, upserts, and filtered search
├── evaluation/
│   ├── dataset.py          # Validated labeled evaluation dataset
│   ├── embedding.py        # Labeled embedding quality and cost metrics
│   ├── retrieval.py        # Recall/precision/MRR/NDCG on actual retrievals
│   ├── deepeval_rag.py     # Official DeepEval RAG metrics and OpenRouter judge
│   ├── model_reasoning.py  # Separate LLM-as-a-Judge analysis
│   ├── deep_eval.py        # Evaluation facade and legacy lexical proxies
│   └── run.py              # Comparative benchmark CLI
├── test/
│   ├── test_crewai_agents.py
│   ├── test_pipeline.py
│   ├── test_qdrant_vector_db.py
│   └── test_evaluation.py
├── .env.example
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.10 through 3.13 (CrewAI 1.x does not currently support Python 3.14)
- Local storage for embedded Qdrant, or a reachable Qdrant server/cloud
- Network access for model downloads and optional OpenRouter judge/generation
- An OpenRouter API key

The first embedding or reranker run downloads model files. Model artifacts are
not included in this repository.

## Installation

CrewAI 1.x requires Python 3.10–3.13. Use Python 3.13 for this project:

```powershell
py -3.13 -m venv .venv313
.\.venv313\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For local development, create the environment file and add the required
OpenRouter credential:

```powershell
Copy-Item .env.example .env
```

## Configuration

Streamlit TOML Secrets are the primary configuration source. For local
development, put the existing flat configuration keys in
`.streamlit/secrets.toml`. On Streamlit Community Cloud, add the same keys in
the app's **Settings → Secrets**. TOML values take precedence over process
environment variables. Alternatively, copy `.env.example` to `.env` for local
development.

The `.streamlit/secrets.toml` file is ignored by Git. Never commit API
credentials. Supported keys include:

| TOML key | Default | Purpose |
|---|---|---|
| `OPENROUTER_API_KEY` | empty | LangGraph generation key; also used by CrewAI unless separately configured |
| `OPENROUTER_MODEL` | `google/gemma-3-27b-it:free` | Primary free model |
| `OPENROUTER_FALLBACK_MODEL` | `qwen/qwen3-4b:free` | Free fallback model |
| `OPENROUTER_BASE_URL` | `https://openrouter.ai/api/v1` | OpenRouter API endpoint |
| `QDRANT_URL` | `data\qdrant` | Local persistent Qdrant directory, or HTTP(S) URL for server/cloud |
| `QDRANT_API_KEY` | empty | Qdrant Cloud/server API key |
| `QDRANT_COLLECTION_NAME` | `russian_rag` | Qdrant collection (must match embedding dimension) |
| `OPENROUTER_HTTP_REFERER` | empty | Optional OpenRouter attribution header |
| `OPENROUTER_APP_TITLE` | `Russian Learning RAG` | Optional app title header |
| `CREWAI_LLM_PROVIDER` | `openrouter` | CrewAI LLM provider |
| `CREWAI_LLM_MODEL` | `OPENROUTER_MODEL` | Optional CrewAI-specific model override |
| `CREWAI_API_KEY` | `OPENROUTER_API_KEY` | Optional CrewAI-specific API credential |
| `CREWAI_BASE_URL` | `OPENROUTER_BASE_URL` | Optional CrewAI-specific OpenAI-compatible endpoint |
| `CREWAI_TIMEOUT_SECONDS` | `120` | Per-agent CrewAI execution time limit |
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
| `INDEX_DIR` | `data/index` | Legacy setting; vector data is stored by Qdrant |

Configured chat models must end with `:free`. The client does not silently
fall back to a paid model.

When `QDRANT_URL` is a filesystem path (the default), the official Qdrant client
uses its persistent local mode. For Qdrant Cloud or a server, set
`QDRANT_URL` to its `https://` endpoint and provide `QDRANT_API_KEY` as needed.
The app creates a missing collection using the active model's embedding
dimension and cosine distance. Existing collections are kept; a dimension or
distance mismatch raises an actionable error instead of deleting/recreating
data. Streamlit sessions use distinct corpus IDs, so one session's uploaded
documents are not returned to another session. Points are persistent and are
not automatically deleted when a Streamlit session ends; configure storage
retention appropriate to your deployment.

To run a local Qdrant server instead of embedded local mode:

```powershell
docker run -p 6333:6333 -p 6334:6334 -v "${PWD}\qdrant_data:/qdrant/storage" qdrant/qdrant
$env:QDRANT_URL = "http://localhost:6333"
$env:QDRANT_COLLECTION_NAME = "russian_rag"
```

For Qdrant Cloud, set `QDRANT_URL` to the cluster HTTPS URL and set
`QDRANT_API_KEY` in `.env` or Streamlit secrets.

## Run the application

```powershell
.\.venv313\Scripts\python.exe -m streamlit run app.py
```

Open the local URL shown by Streamlit, choose a CEFR level, optionally upload
study materials in the sidebar, select **LangGraph Workflows** or **CrewAI
Multi-Agent System**, and enter a question in Russian or English. The selector
instantiates and calls only the chosen engine. CrewAI uses its own configuration
and selected specialists; LangGraph uses its existing StateGraph and OpenRouter
generator. Both can use the same RAG pipeline and persistent student profile.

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

The benchmark expects a JSON dataset with document-level relevance labels:

```json
{
  "relevance_field": "document_id",
  "documents": [
    {
      "id": "lesson-nouns",
      "text": "Russian nouns change form according to grammatical case.",
      "metadata": {"source": "grammar.txt"}
    }
  ],
  "queries": [
    {
      "query": "Why do Russian nouns change form?",
      "relevant_ids": ["lesson-nouns"],
      "expected_output": "Russian noun endings change to mark grammatical case."
    }
  ]
}
```

Use the same dataset when comparing embedding models, retrieval strategies,
chunk sizes/overlaps, or Top-K values. The workflow stores each model's vectors
in a separate, dimension-compatible Qdrant evaluation collection and evaluates
the results returned by Qdrant:

```powershell
python -m evaluation.run `
  --dataset evaluation\my_dataset.json `
  --models intfloat/multilingual-e5-base sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 `
  --k 1 3 5 10 20 `
  --strategies dense hybrid `
  --chunking 700:100 900:150 `
  --output reports\evaluation.json
```

Optional official DeepEval RAG metrics use the configured OpenRouter model as a
custom DeepEval judge and require `expected_output` for every query:

```powershell
python -m evaluation.run --dataset evaluation\my_dataset.json --deepeval --output reports\deepeval.json
```

The benchmark reports:

- **Embedding evaluation:** dimension, estimated float32 vector bytes, embedding
  latency/throughput, labeled relevant-vs-irrelevant cosine diagnostics, and
  embedding-ranking MRR. Similarity alone is not treated as proof of quality.
- **Retrieval evaluation:** Recall@K, Precision@K, MRR@K, Hit Rate@K, NDCG@K,
  relevant-document coverage, latency, and queries with no relevant result.
  Metrics use the actual Qdrant-backed retriever.
- **DeepEval library:** Contextual Relevancy, Contextual Precision, and
  Contextual Recall, with the judge's score and reasoning for each query.
- **Model-based reasoning:** optional `--judge` scoring of retrieved context
  relevance, answerability, irrelevant chunks, and redundancy. This is
  LLM-as-a-Judge evaluation, **not Minimum Bayes Risk (MBR)**.
- **Comparison/recommendation:** the highest measured NDCG@max-K configuration,
  with MRR and retrieval latency as tie-breakers. Recommendations apply only
  to the supplied labeled benchmark.

The result JSON includes the metric structure below; score values must come
from running the benchmark, so this repository does not claim results for an
unprovided knowledge base:

```json
{
  "embedding_results": [
    {
      "embedding_dimension": "<measured>",
      "raw_vector_storage_bytes": "<measured>",
      "labeled_semantic_similarity": {
        "mean_reciprocal_rank": "<measured>",
        "relevance_margin": "<measured>"
      }
    }
  ],
  "retrieval_results": [
    {
      "metrics": {
        "5": {
          "recall@5": "<measured>",
          "precision@5": "<measured>",
          "mrr@5": "<measured>",
          "hit_rate@5": "<measured>",
          "ndcg@5": "<measured>",
          "relevant_document_coverage@5": "<measured>"
        }
      }
    }
  ],
  "deepeval_results": [
    {
      "library": "deepeval",
      "mean_scores": {
        "contextual_relevancy": "<measured>",
        "contextual_precision": "<measured>",
        "contextual_recall": "<measured>"
      }
    }
  ]
}
```

Run the test suite with `python -m pytest -q`.

## Data and privacy

- Uploaded files are persisted in Qdrant and scoped to their Streamlit session.
- The application does not ship a dataset or a private document corpus.
- Uploaded chunks persist in the configured Qdrant storage and require a
  retention/deletion policy appropriate to the deployment.
- User text is sent to the provider configured for the selected execution engine.
- When `--deepeval` or `--judge` is enabled, evaluation queries and retrieved
  chunks are also sent to the configured OpenRouter judge.
- API credentials are read from Streamlit secrets, `.env`, or environment.
- `.env`, model caches, vector indexes, and generated Python caches are ignored
  by Git.

Do not upload confidential documents unless they are appropriate for the
selected provider and deployment context.

## Limitations

- Qdrant persistence stores vectors and chunk payloads, while Streamlit session
  scopes intentionally prevent cross-session retrieval. Reusing a corpus ID is
  required for an application-specific persistent corpus across restarts.
- The default reranker requires downloading model weights and may require
  additional memory.
- Free OpenRouter models may be unavailable or rate-limited.
- DuckDuckGo support exists as a standalone search helper and is not currently
  inserted into the RAG answer workflow.
- No project-specific relevance dataset is included, so evaluation metrics
  must not be interpreted as measured knowledge-base performance until one is
  supplied.
- Conversation context is passed from recent chat turns to the selected engine;
  student learning profiles are persisted separately in SQLite.

## Future improvements

- Add retention and deletion controls for persistent user-uploaded vectors
- Add source filtering and duplicate-document controls to the UI
- Integrate web evidence through an explicit consent and citation flow
- Add a project-specific relevance dataset and periodically rerun benchmarks
- Add multilingual semantic evaluation
- Add deployment configuration for a managed hosting environment

## Author

Portfolio project: Russian Learning Agentic RAG.

## License

A license has not been selected. Add a license file before public GitHub
publication if you intend to allow reuse.
