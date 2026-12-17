# Self-Healing RAG Pipeline

**An intelligent, self-correcting Retrieval-Augmented Generation system built with Python, LangGraph, Ollama, and ChromaDB.**

A modular RAG pipeline that improves answer reliability through vector retrieval, automatic fallback, context validation, LLM-based critique, and bounded recovery loops.

## Architecture

```mermaid
flowchart TD
    A[User Query] --> B[Query Rewriting]
    B --> C[Vector Retrieval]
    C --> D{Useful Results?}
    D -->|Yes| E[Context Validation]
    D -->|No / Error| F[Lexical Fallback]
    F --> E
    E --> G[LLM Answer Generation]
    G --> H[LLM Answer Critique]
    H -->|Approved| I[Final Answer]
    H -->|Needs Repair| B
    H -->|Retry Limit Reached| J[Safe Fallback]
```

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | Python, FastAPI |
| Workflow Orchestration | LangGraph |
| Vector Database | ChromaDB |
| Embeddings | Ollama – Nomic Embed Text |
| LLM | Ollama – Qwen 2.5 |
| Retrieval | Vector Search + Lexical Fallback |
| Frontend | React, Vite |
| Evaluation | Custom RAG Evaluation Pipeline |

## Key Engineering Features

- **Self-Healing Workflow:** LangGraph state machine with conditional routing and bounded retries.
- **Vector-First Retrieval:** Semantic search using locally generated embeddings and ChromaDB.
- **Automatic Recovery:** Lexical retrieval fallback when vector search fails or returns weak results.
- **LLM-Based Generation:** Context-grounded answer generation using a local language model.
- **Self-Critique:** LLM evaluates answer relevance, grounding, and source citations.
- **Quality Gates:** Context validation and citation checks before accepting responses.
- **Fault Tolerance:** Controlled recovery paths for retrieval and generation failures.
- **Local-First Architecture:** Document processing, embeddings, and inference run locally.

## Project Structure

```text
Selfhealingragpipeline/
├── frontend/
├── src/self_healing_rag/
│   ├── api.py
│   ├── graph.py
│   ├── nodes.py
│   ├── retrieval.py
│   ├── vector_store.py
│   ├── llm.py
│   ├── index.py
│   └── evaluation.py
├── data/
├── tests/
├── docs/
├── .env.example
├── pyproject.toml
└── README.md
```

## Getting Started

```powershell
git clone https://github.com/RishikaReddyMusku/Selfhealingragpipeline.git
cd Selfhealingragpipeline

python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -e ".[dev,pdf]"

ollama pull nomic-embed-text
ollama pull qwen2.5:7b-instruct

Copy-Item .env.example .env
```

Configure `.env`:

```env
LLM_PROVIDER=ollama
USE_LLM=true
LLM_FALLBACK_ENABLED=false

OLLAMA_MODEL=qwen2.5:7b-instruct
OLLAMA_EMBEDDING_MODEL=nomic-embed-text

RETRIEVAL_BACKEND=vector
RERANK_BACKEND=none
```

Start the backend:

```powershell
uvicorn self_healing_rag.api:app --reload --host 127.0.0.1 --port 8000
```

Start the frontend in a separate terminal:

```powershell
cd frontend
npm install
npm run dev
```

## Engineering Focus

Designed to explore reliable LLM application development through:

- Stateful AI workflow orchestration.
- Semantic retrieval and fallback strategies.
- LLM-based quality assurance.
- Controlled retries and failure recovery.
- Grounded generation and source attribution.
- Modular backend and frontend architecture.

## Future Enhancements

- Retrieval benchmarking with Recall@k, MRR, and nDCG.
- Baseline versus self-healing RAG evaluation.
- Latency and resource monitoring.
- Automated CI/CD and containerized deployment.

---

**Built as a portfolio project exploring reliability, fault tolerance, and quality control in production-oriented RAG systems.**