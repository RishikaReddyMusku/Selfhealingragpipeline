
import math
import re
from collections import Counter
from self_healing_rag.reranker import rerank_documents
from self_healing_rag.config import settings
from self_healing_rag.index import load_local_index
from self_healing_rag.state import RetrievedDocument
from self_healing_rag.vector_store import retrieve_from_vector_index

TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9]+")
def retrieve_documents(
    query: str,
    index_path: str = "data/index/chunks.jsonl",
    top_k: int = 4,
) -> list[RetrievedDocument]:
    """
    Retrieve candidate documents and rerank them using Cohere.
    """

    if not query.strip():
        return []

    candidate_docs = []

    if settings.retrieval_backend.lower().strip() == "vector":
        try:
            vector_docs = retrieve_from_vector_index(
                query=query,
                top_k=max(top_k * 3, top_k),
            )

            if (
                vector_docs
                and max(doc["score"] for doc in vector_docs) >= 0.15
            ):
                print(
                    f"Retrieval: vector search returned "
                    f"{len(vector_docs)} candidates."
                )
                candidate_docs = vector_docs

            else:
                print(
                    "Retrieval: vector search returned no useful results; "
                    "using lexical fallback."
                )

        except Exception as exc:
            print(
                f"Retrieval: vector search failed; "
                f"using lexical fallback. Reason: {exc}"
            )

    else:
        print("Retrieval: using lexical search.")

    if not candidate_docs:
        candidate_docs = retrieve_from_local_index(
            query=query,
            index_path=index_path,
            top_k=max(top_k * 3, top_k),
        )

    if not candidate_docs:
        return []

    print(
        f"Retrieval: reranking {len(candidate_docs)} candidate chunks."
    )

    return rerank_documents(
        query=query,
        documents=candidate_docs,
        top_k=top_k,
    )

def retrieve_from_local_index(
    query: str,
    index_path: str = "data/index/chunks.jsonl",
    top_k: int = 4,
) -> list[RetrievedDocument]:
    """Retrieve chunks using lexical cosine similarity."""
    chunks = load_local_index(index_path)
    query_terms = _token_counts(query)

    if not chunks or not query_terms:
        return []

    scored_docs: list[RetrievedDocument] = []

    for chunk in chunks:
        chunk_terms = _token_counts(chunk.content)
        score = _cosine_similarity(query_terms, chunk_terms)

        if score > 0:
            scored_docs.append({
                "content": chunk.content,
                "source": chunk.source,
                "score": score,
            })

    return sorted(
        scored_docs,
        key=lambda item: item["score"],
        reverse=True,
    )[:top_k]


def _token_counts(text: str) -> Counter[str]:
    return Counter(
        token.lower()
        for token in TOKEN_PATTERN.findall(text)
    )


def _cosine_similarity(
    left: Counter[str],
    right: Counter[str],
) -> float:
    common_terms = set(left) & set(right)

    dot_product = sum(
        left[term] * right[term]
        for term in common_terms
    )

    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))

    if left_norm == 0 or right_norm == 0:
        return 0.0

    return dot_product / (left_norm * right_norm)
