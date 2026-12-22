from __future__ import annotations

import math
from time import perf_counter
from typing import Any, Callable, Iterable

from langchain_core.documents import Document

from evaluation.dataset import EvaluationQuery


def _document_identifier(document: Document, field: str) -> str | None:
    value = document.metadata.get(field)
    if value is None and field == "chunk_id":
        value = document.metadata.get("document_id")
    return None if value is None else str(value)


def evaluate_retrieval(
    queries: Iterable[EvaluationQuery],
    retrieve: Callable[[str, int], list[Document]],
    relevance_field: str,
    k_values: Iterable[int] = (1, 3, 5, 10, 20),
) -> dict[str, Any]:
    query_list = list(queries)
    ks = sorted(set(int(k) for k in k_values))
    if not query_list:
        raise ValueError("At least one labeled query is required")
    if not ks or any(k <= 0 for k in ks):
        raise ValueError("k_values must contain positive integers")

    per_k: dict[int, list[dict[str, float]]] = {k: [] for k in ks}
    cases: list[dict[str, Any]] = []
    retrieved_relevant: dict[int, set[str]] = {k: set() for k in ks}
    all_relevant = set().union(*(query.relevant_ids for query in query_list))
    latencies_ms: list[float] = []
    maximum_k = max(ks)

    for query in query_list:
        started = perf_counter()
        documents = retrieve(query.query, maximum_k)
        latencies_ms.append((perf_counter() - started) * 1000)
        ranked_ids = [_document_identifier(document, relevance_field) for document in documents]
        ranked_ids = [identifier for identifier in ranked_ids if identifier is not None]
        relevant_set = set(query.relevant_ids)

        first_rank_by_id: dict[str, int] = {}
        for rank, identifier in enumerate(ranked_ids, start=1):
            first_rank_by_id.setdefault(identifier, rank)
        first_relevant_rank = min(
            (
                rank
                for identifier, rank in first_rank_by_id.items()
                if identifier in relevant_set
            ),
            default=None,
        )
        if first_relevant_rank is None:
            cases.append(
                {
                    "query": query.query,
                    "expected_relevant_ids": sorted(relevant_set),
                    "retrieved_ids": ranked_ids,
                    "failure": "No relevant document retrieved at the maximum configured K.",
                }
            )

        for k in ks:
            relevant_ranks = [
                rank
                for identifier, rank in first_rank_by_id.items()
                if identifier in relevant_set and rank <= k
            ]
            hits = len(relevant_ranks)
            reciprocal_rank = (
                1.0 / first_relevant_rank
                if first_relevant_rank is not None and first_relevant_rank <= k
                else 0.0
            )
            dcg = sum(1.0 / math.log2(rank + 1) for rank in relevant_ranks)
            ideal_relevant_count = min(k, len(relevant_set))
            ideal_dcg = sum(
                1.0 / math.log2(rank + 1)
                for rank in range(1, ideal_relevant_count + 1)
            )
            per_k[k].append(
                {
                    "recall": hits / len(relevant_set),
                    "precision": hits / k,
                    "mrr": reciprocal_rank,
                    "hit_rate": float(hits > 0),
                    "ndcg": dcg / ideal_dcg if ideal_dcg else 0.0,
                }
            )
            retrieved_relevant[k].update(
                identifier
                for identifier, rank in first_rank_by_id.items()
                if identifier in relevant_set and rank <= k
            )

    metrics: dict[str, Any] = {}
    for k in ks:
        rows = per_k[k]
        metrics[str(k)] = {
            f"recall@{k}": sum(row["recall"] for row in rows) / len(rows),
            f"precision@{k}": sum(row["precision"] for row in rows) / len(rows),
            f"mrr@{k}": sum(row["mrr"] for row in rows) / len(rows),
            f"hit_rate@{k}": sum(row["hit_rate"] for row in rows) / len(rows),
            f"ndcg@{k}": sum(row["ndcg"] for row in rows) / len(rows),
            f"relevant_document_coverage@{k}": (
                len(retrieved_relevant[k]) / len(all_relevant) if all_relevant else 0.0
            ),
        }

    sorted_latencies = sorted(latencies_ms)
    p95_index = max(0, math.ceil(0.95 * len(sorted_latencies)) - 1)
    return {
        "query_count": len(query_list),
        "k_values": ks,
        "metrics": metrics,
        "latency_ms": {
            "mean": sum(latencies_ms) / len(latencies_ms),
            "p95": sorted_latencies[p95_index],
        },
        "failure_cases": cases,
    }
