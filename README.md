# Self-Healing RAG Pipeline

**An intelligent, self-healing Retrieval-Augmented Generation (RAG) system built to deliver context-aware, grounded, and reliable AI responses.**

## Overview

The Self-Healing RAG Pipeline is an AI-powered Rag system that combines semantic retrieval, large language models, and stateful workflow orchestration to generate reliable, context-grounded answers.

Built with **LangGraph, FastAPI, ChromaDB, LLMs**, the system goes beyond basic RAG by incorporating answer evaluation, self-critique, and automated recovery into its workflow.

## Key Features

- **Semantic Document Retrieval:** Retrieves relevant information from uploaded documents using vector embeddings.
- **Context-Grounded Generation:** Generates answers based on retrieved document context.
- **LLM-Powered Self-Critique:** Evaluates generated responses for relevance and answer quality.
- **Self-Healing Workflow:** Uses structured AI orchestration to support response validation and recovery.
- **Stateful AI Orchestration:** Implements multi-step workflows using LangGraph.
- **Interactive Dashboard:** Provides a React-based interface for interacting with the RAG system.

## System Architecture

```mermaid
flowchart TD
    A[User Query] --> B[Query Processing]
    B --> C[Semantic Retrieval]
    C --> D[Context Validation]
    D --> E[LLM Answer Generation]
    E --> F[LLM Self-Critique]
    F --> G{Quality Check}
    G -->|Pass| H[Final Answer]
    G -->|Needs Improvement| I[Recovery Workflow]
    I --> E
```

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Backend | FastAPI |
| AI Orchestration | LangGraph |
| Vector Database | ChromaDB |
| Embedding Model | Nomic Embed Text |
| Language Model | Qwen 2.5 7B Instruct |
| Frontend | React, Vite |
| API Communication | REST |

## Engineering Highlights

This project demonstrates practical experience in:

- Designing modular AI application architectures.
- Building multi-stage LLM workflows.
- Implementing Retrieval-Augmented Generation systems.
- Integrating embedding models and vector databases.
- Orchestrating stateful AI applications with LangGraph.
- Developing backend APIs using FastAPI.
- Evaluating LLM-generated responses.
- Building full-stack AI applications.
- Running and integrating locally hosted language models.









**Built to explore reliable AI engineering through retrieval, orchestration, evaluation, and self-healing LLM workflows.**