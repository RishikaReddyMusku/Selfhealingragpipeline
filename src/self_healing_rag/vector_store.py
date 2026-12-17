
import json
from pathlib import Path
from urllib import request

from self_healing_rag.config import settings
from self_healing_rag.documents import DocumentChunk
from self_healing_rag.state import RetrievedDocument


class OllamaEmbeddingFunction:
    def __init__(self, model: str, base_url: str):
        self.model = model
        self.base_url = base_url.rstrip("/")

    def name(self) -> str:
        return "ollama"

    def get_config(self) -> dict:
        return {
            "model": self.model,
            "base_url": self.base_url,
        }

    @staticmethod
    def build_from_config(config: dict):
        return OllamaEmbeddingFunction(**config)

    def __call__(self, input: list[str]) -> list[list[float]]:
        return self.embed_documents(input)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        payload = {
            "model": self.model,
            "input": texts,
        }

        body = json.dumps(payload).encode("utf-8")

        http_request = request.Request(
            f"{self.base_url}/api/embed",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        with request.urlopen(http_request, timeout=180) as response:
            data = json.loads(response.read().decode("utf-8"))

        embeddings = data.get("embeddings")

        if not embeddings or len(embeddings) != len(texts):
            raise RuntimeError("Ollama returned invalid embeddings.")

        return embeddings

    def embed_query(self, input: str = None, **kwargs) -> list[float]:
        text = input or kwargs.get("text")

        if not text:
            raise ValueError("Query text cannot be empty.")

        return self.embed_documents([text])[0]




def _get_collection(
    persist_directory: str | Path,
    collection_name: str,
):
    import chromadb

    Path(persist_directory).mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(
        path=str(persist_directory)
    )

    embedding_function = OllamaEmbeddingFunction(
        model=settings.ollama_embedding_model,
        base_url=settings.ollama_base_url,
    )

    return client.get_or_create_collection(
        name=collection_name,
        embedding_function=embedding_function,
        metadata={"hnsw:space": "cosine"},
    )


def build_vector_index(
    chunks: list[DocumentChunk],
    persist_directory: str | Path = settings.vector_store_path,
    collection_name: str = settings.vector_collection_name,
) -> int:
    if not chunks:
        return 0

    collection = _get_collection(
        persist_directory,
        collection_name,
    )

    # Upsert in batches to avoid sending too much text in one request.
    batch_size = 32

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]

        collection.upsert(
            ids=[chunk.chunk_id for chunk in batch],
            documents=[chunk.content for chunk in batch],
            metadatas=[
                {
                    "source": chunk.source,
                    "chunk_id": chunk.chunk_id,
                }
                for chunk in batch
            ],
        )

    return len(chunks)


def retrieve_from_vector_index(
    query: str,
    persist_directory: str | Path = settings.vector_store_path,
    collection_name: str = settings.vector_collection_name,
    top_k: int = 4,
) -> list[RetrievedDocument]:
    if not query.strip():
        return []

    collection = _get_collection(
        persist_directory,
        collection_name,
    )

    if collection.count() == 0:
        return []
    query_embedding = OllamaEmbeddingFunction(
    model=settings.ollama_embedding_model,
    base_url=settings.ollama_base_url,
).embed_query(query)

    results = collection.query(
    query_embeddings=[query_embedding],
    n_results=min(top_k, collection.count()),
)

    documents = results.get("documents", [[]])[0] or []
    metadatas = results.get("metadatas", [[]])[0] or []
    distances = results.get("distances", [[]])[0] or []

    retrieved: list[RetrievedDocument] = []

    for content, metadata, distance in zip(
        documents,
        metadatas,
        distances,
    ):
        if not content:
            continue

        score = 1.0 - float(distance)
        score = max(0.0, min(1.0, score))

        metadata = metadata or {}

        retrieved.append({
            "content": content,
            "source": str(metadata.get("source", "unknown")),
            "score": score,
        })

    return retrieved
