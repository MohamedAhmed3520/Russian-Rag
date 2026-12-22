from __future__ import annotations

from time import perf_counter
from typing import Any, Iterable

from langchain_core.documents import Document

from evaluation.dataset import EvaluationQuery


def _cosine(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Embedding vectors have inconsistent dimensions")
    left_norm = sum(value * value for value in left) ** 0.5
    right_norm = sum(value * value for value in right) ** 0.5
    if not left_norm or not right_norm:
        return 0.0
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


def evaluate_embeddings(
    model: Any,
    documents: list[Document],
    queries: Iterable[EvaluationQuery],
    relevance_field: str,
) -> dict[str, Any]:
    query_list = list(queries)
    clear_cache = getattr(model, "clear_cache", None)
    if callable(clear_cache):
        clear_cache()
    started = perf_counter()
    document_vectors = model.embed_documents(documents)
    document_embedding_seconds = perf_counter() - started
    if len(document_vectors) != len(documents):
        raise ValueError("Embedding model returned a different number of vectors than documents")

    started = perf_counter()
    query_vectors = [model.embed_query(query.query) for query in query_list]
    query_embedding_seconds = perf_counter() - started
    dimension = int(model.dimension)
    if any(len(vector) != dimension for vector in document_vectors):
        raise ValueError("Document embedding dimension does not match the model configuration")
    if any(len(vector) != dimension for vector in query_vectors):
        raise ValueError("Query embedding dimension does not match the model configuration")

    reciprocal_ranks: list[float] = []
    positive_similarities: list[float] = []
    negative_similarities: list[float] = []
    for query, query_vector in zip(query_list, query_vectors):
        ranked: list[tuple[float, bool]] = []
        for document, vector in zip(documents, document_vectors):
            similarity = _cosine(query_vector, vector)
            identifier = document.metadata.get(relevance_field)
            if identifier is None and relevance_field == "chunk_id":
                identifier = document.metadata.get("document_id")
            relevant = identifier is not None and str(identifier) in query.relevant_ids
            ranked.append((similarity, relevant))
            (positive_similarities if relevant else negative_similarities).append(similarity)
        ranked.sort(key=lambda item: item[0], reverse=True)
        rank = next((index for index, (_, relevant) in enumerate(ranked, start=1) if relevant), None)
        reciprocal_ranks.append(1.0 / rank if rank is not None else 0.0)

    mean_positive = (
        sum(positive_similarities) / len(positive_similarities)
        if positive_similarities
        else None
    )
    mean_negative = (
        sum(negative_similarities) / len(negative_similarities)
        if negative_similarities
        else None
    )
    document_bytes = len(documents) * dimension * 4
    return {
        "model_name": str(getattr(model, "model_name", type(model).__name__)),
        "embedding_dimension": dimension,
        "document_count": len(documents),
        "raw_vector_storage_bytes": document_bytes,
        "storage_estimate": "float32 vector payload only; excludes Qdrant payload and index overhead",
        "document_embedding_latency_ms": document_embedding_seconds * 1000,
        "query_embedding_latency_ms_mean": query_embedding_seconds * 1000 / len(query_list),
        "chunks_per_second": (
            len(documents) / document_embedding_seconds
            if document_embedding_seconds > 0
            else None
        ),
        "labeled_semantic_similarity": {
            "mean_relevant_cosine": mean_positive,
            "mean_non_relevant_cosine": mean_negative,
            "relevance_margin": (
                mean_positive - mean_negative
                if mean_positive is not None and mean_negative is not None
                else None
            ),
            "mean_reciprocal_rank": sum(reciprocal_ranks) / len(reciprocal_ranks),
            "interpretation": (
                "Label-aware diagnostic over this dataset; cosine similarity alone "
                "does not establish embedding quality."
            ),
        },
    }
