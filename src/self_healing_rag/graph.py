from datetime import datetime, timezone
from time import perf_counter

from langgraph.graph import END, StateGraph

from self_healing_rag.config import settings
from self_healing_rag.nodes import (
    clarify_question,
    critique_answer,
    fallback_answer,
    finalize_answer,
    generate_answer,
    grade_context,
    retrieve_documents,
    rewrite_query,
)
from self_healing_rag.state import RAGState


def route_after_context_grade(state: RAGState) -> str:
    """Route only after honoring the explicit context-grader decision."""
    if state.get("context_approved", False):
        return "generate_answer"

    retrieval_attempts = state.get("retrieval_attempts", 0)
    max_retrieval_attempts = state.get(
        "max_retrieval_attempts",
        settings.max_retrieval_retries,
    )
    total_retries = retrieval_attempts + state.get("generation_attempts", 0)
    max_attempts = state.get("max_attempts", settings.max_attempts)

    if retrieval_attempts >= max_retrieval_attempts or total_retries >= max_attempts:
        return "fallback_answer"

    return "rewrite_query"


def route_after_critique(state: RAGState) -> str:
    critique = state["critique"]
    retrieval_attempts = state.get("retrieval_attempts", 0)
    max_retrieval_attempts = state.get(
        "max_retrieval_attempts",
        settings.max_retrieval_retries,
    )
    generation_attempts = state.get("generation_attempts", 0)
    max_generation_attempts = state.get(
        "max_generation_attempts",
        settings.max_generation_retries,
    )

    if critique["approved"]:
        return "finalize_answer"

    total_retries = retrieval_attempts + generation_attempts
    max_attempts = state.get("max_attempts", settings.max_attempts)
    if total_retries >= max_attempts:
        return "fallback_answer"

    if critique["retry_type"] == "clarify":
        return "clarify_question"

    if critique["retry_type"] in {"rewrite_query", "retrieve_again"}:
        if retrieval_attempts >= max_retrieval_attempts:
            return "fallback_answer"
        return "rewrite_query"

    if critique["retry_type"] == "regenerate":
        if generation_attempts >= max_generation_attempts:
            return "fallback_answer"
        return "generate_answer"

    return "fallback_answer"


def build_graph():
    graph = StateGraph(RAGState)

    graph.add_node("rewrite_query", rewrite_query)
    graph.add_node("retrieve_documents", retrieve_documents)
    graph.add_node("grade_context", grade_context)
    graph.add_node("generate_answer", generate_answer)
    graph.add_node("critique_answer", critique_answer)
    graph.add_node("clarify_question", clarify_question)
    graph.add_node("finalize_answer", finalize_answer)
    graph.add_node("fallback_answer", fallback_answer)

    graph.set_entry_point("rewrite_query")
    graph.add_edge("rewrite_query", "retrieve_documents")
    graph.add_edge("retrieve_documents", "grade_context")
    graph.add_conditional_edges(
        "grade_context",
        route_after_context_grade,
        {
            "rewrite_query": "rewrite_query",
            "generate_answer": "generate_answer",
            "fallback_answer": "fallback_answer",
        },
    )
    graph.add_edge("generate_answer", "critique_answer")
    graph.add_conditional_edges(
        "critique_answer",
        route_after_critique,
        {
            "rewrite_query": "rewrite_query",
            "generate_answer": "generate_answer",
            "clarify_question": "clarify_question",
            "finalize_answer": "finalize_answer",
            "fallback_answer": "fallback_answer",
        },
    )
    graph.add_edge("finalize_answer", END)
    graph.add_edge("clarify_question", END)
    graph.add_edge("fallback_answer", END)

    return graph.compile()


def ask(question: str, index_path: str | None = None) -> str:
    result = ask_with_trace(question, index_path=index_path)
    return result["final_answer"]


def ask_with_trace(question: str, index_path: str | None = None) -> RAGState:
    app = build_graph()
    run_started_at = perf_counter()
    run_started_iso = datetime.now(timezone.utc).isoformat()
    max_retrieval_attempts = settings.max_retrieval_retries
    max_generation_attempts = settings.max_generation_retries
    result = app.invoke(
        {
            "question": question,
            "index_path": index_path or settings.local_index_path,
            "attempt": 0,
            "max_attempts": settings.max_attempts,
            "retrieval_attempts": 0,
            "generation_attempts": 0,
            "max_retrieval_attempts": max_retrieval_attempts,
            "max_generation_attempts": max_generation_attempts,
            "run_started_at": run_started_at,
            "run_started_iso": run_started_iso,
            "trace": [],
        }
    )
    trace = result.get("trace", [])
    result["metrics"] = {
        "total_elapsed_ms": round((perf_counter() - run_started_at) * 1000, 2),
        "total_steps": len(trace),
        "retrieval_attempts": result.get("retrieval_attempts", 0),
        "generation_attempts": result.get("generation_attempts", 0),
    }
    return result
