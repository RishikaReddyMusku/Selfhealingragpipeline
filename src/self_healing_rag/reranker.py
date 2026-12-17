import cohere

from self_healing_rag.config import settings
from self_healing_rag.state import RetrievedDocument


def rerank_documents(
    query: str,
    documents: list[RetrievedDocument],
    top_k: int = 4,
) -> list[RetrievedDocument]:
    """Rerank retrieved documents using Cohere."""

    if not documents:
        return []

    if not settings.cohere_api_key:
        raise RuntimeError(
            "COHERE_API_KEY is missing. Configure it in your .env file."
        )

    client = cohere.ClientV2(
        api_key=settings.cohere_api_key
    )

        try:
        response = client.rerank(
            model=settings.cohere_rerank_model,
            query=query,
            documents=[doc["content"] for doc in documents],
            top_n=min(top_k, len(documents)),
        )
    except Exception as exc:
        print(f"Reranking: Cohere unavailable; keeping retrieval order. {exc}")
        return documents[:top_k]

    reranked_documents = []

    for result in response.results:
        document = documents[result.index].copy()

        # Replace the retrieval score with Cohere's relevance score.
        document["score"] = float(result.relevance_score)

        reranked_documents.append(document)

    print(
        f"Reranking: Cohere reordered "
        f"{len(reranked_documents)} chunks."
    )

    return reranked_documents