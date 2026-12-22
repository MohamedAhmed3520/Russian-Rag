from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from langchain_core.documents import Document

from config import get_settings
from evaluation.dataset import load_dataset
from evaluation.embedding import evaluate_embeddings
from evaluation.model_reasoning import (
    ModelBasedReasoningEvaluator,
    OpenRouterRetrievalJudge,
)
from evaluation.retrieval import evaluate_retrieval
from rag.retriever import Retriever
from rag.splitter import DocumentSplitter
from rag.generator import OpenRouterClient


def _parse_chunking(value: str) -> tuple[int, int] | None:
    if value.lower() == "none":
        return None
    match = re.fullmatch(r"(\d+):(\d+)", value)
    if not match:
        raise argparse.ArgumentTypeError("Chunking must be 'size:overlap' or 'none'")
    size, overlap = (int(part) for part in match.groups())
    if size <= 0 or overlap < 0 or overlap >= size:
        raise argparse.ArgumentTypeError("Chunking requires size > overlap >= 0")
    return size, overlap


def _prepare_documents(
    documents: tuple[Document, ...],
    chunking: tuple[int, int] | None,
) -> list[Document]:
    if chunking is not None:
        size, overlap = chunking
        return DocumentSplitter().split_documents(
            list(documents),
            chunk_size=size,
            chunk_overlap=overlap,
        )
    prepared: list[Document] = []
    for document in documents:
        metadata = dict(document.metadata)
        metadata.setdefault("chunk_id", str(metadata.get("document_id", len(prepared))))
        prepared.append(Document(page_content=document.page_content, metadata=metadata))
    return prepared


def _collection_name(base: str, model_name: str, dimension: int) -> str:
    digest = hashlib.sha256(f"{model_name}|{dimension}".encode("utf-8")).hexdigest()[:10]
    prefix = re.sub(r"[^a-zA-Z0-9_-]", "_", base)[:48].rstrip("_-") or "rag"
    return f"{prefix}_eval_{digest}"


def _row_result(
    model_name: str,
    chunking: tuple[int, int] | None,
    strategy: str,
    rerank: bool,
    report: dict[str, Any],
) -> dict[str, Any]:
    return {
        "embedding_model": model_name,
        "chunking": (
            {"size": chunking[0], "overlap": chunking[1]}
            if chunking is not None
            else "dataset documents treated as chunks"
        ),
        "retrieval_strategy": strategy,
        "reranking": rerank,
        "retrieval_latency_scope": (
            "Query embedding plus retriever (and optional reranker); "
            "Qdrant client/model are already initialized."
        ),
        **report,
    }


def run_evaluation(
    dataset_path: str | Path,
    model_names: list[str] | None = None,
    k_values: list[int] | None = None,
    strategies: list[str] | None = None,
    chunking_configs: list[tuple[int, int] | None] | None = None,
    rerank: bool = False,
    use_judge: bool = False,
    use_deepeval: bool = False,
) -> dict[str, Any]:
    from rag.embeddings import EmbeddingModel

    settings = get_settings()
    dataset = load_dataset(dataset_path)
    selected_models = model_names or [settings.embedding_model]
    selected_ks = k_values or [1, 3, 5, 10, 20]
    selected_strategies = strategies or ["dense", "hybrid"]
    selected_chunking = chunking_configs or [(settings.chunk_size, settings.chunk_overlap)]
    if dataset.relevance_field == "chunk_id" and any(
        config is not None for config in selected_chunking
    ):
        raise ValueError(
            "Chunk-ID relevance requires --chunking none; use document_id labels "
            "when comparing chunking configurations."
        )
    if any(strategy not in {"dense", "hybrid"} for strategy in selected_strategies):
        raise ValueError("Retrieval strategies must be 'dense' or 'hybrid'")
    if use_judge and not settings.openrouter_api_key:
        raise ValueError("Set OPENROUTER_API_KEY before enabling the LLM-as-a-Judge evaluation")
    if use_deepeval:
        if not settings.openrouter_api_key:
            raise ValueError("Set OPENROUTER_API_KEY before enabling DeepEval metrics")
        if any(not query.expected_output for query in dataset.queries):
            raise ValueError(
                "DeepEval metrics require expected_output for every query in the dataset"
            )

    embedding_results: list[dict[str, Any]] = []
    retrieval_results: list[dict[str, Any]] = []
    judge_results: list[dict[str, Any]] = []
    deepeval_results: list[dict[str, Any]] = []

    for model_name in selected_models:
        model = EmbeddingModel(model_name)
        for chunking in selected_chunking:
            documents = _prepare_documents(dataset.documents, chunking)
            embedding_results.append(
                {
                    **evaluate_embeddings(
                        model,
                        documents,
                        dataset.queries,
                        dataset.relevance_field,
                    ),
                    "chunking": (
                        {"size": chunking[0], "overlap": chunking[1]}
                        if chunking is not None
                        else "dataset documents treated as chunks"
                    ),
                }
            )
            collection_name = _collection_name(
                settings.qdrant_collection_name,
                model_name,
                model.dimension,
            )
            corpus_documents = json.dumps(
                [
                    {
                        "text": document.page_content,
                        "metadata": document.metadata,
                    }
                    for document in documents
                ],
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            corpus_id = hashlib.sha256(corpus_documents.encode("utf-8")).hexdigest()
            reranker = None
            if rerank:
                from rag.reranker import Reranker

                reranker = Reranker(settings.reranker_model, fail_on_error=True)

            for strategy in selected_strategies:
                retriever = Retriever(
                    documents,
                    model,
                    rrf_k=settings.rrf_k,
                    corpus_id=corpus_id,
                    collection_name=collection_name,
                )
                query_documents: list[list[Document]] = []

                def retrieve(query: str, top_k: int) -> list[Document]:
                    model.clear_cache()
                    found = retriever.retrieve(
                        query,
                        top_k=top_k,
                        use_bm25=strategy == "hybrid",
                        use_vector_db=True,
                        similarity_threshold=settings.similarity_threshold,
                    )
                    if reranker is not None:
                        found = reranker.rerank(query, found)
                    query_documents.append(found)
                    return found

                retrieval_report = evaluate_retrieval(
                    dataset.queries,
                    retrieve,
                    dataset.relevance_field,
                    selected_ks,
                )
                result = _row_result(
                    model_name,
                    chunking,
                    strategy,
                    rerank,
                    retrieval_report,
                )
                result["qdrant_collection"] = collection_name
                retrieval_results.append(result)

                if use_judge:
                    judge = OpenRouterRetrievalJudge(OpenRouterClient())
                    query_results = list(zip(dataset.queries, query_documents))
                    judge_results.append(
                        {
                            "embedding_model": model_name,
                            "chunking": result["chunking"],
                            "retrieval_strategy": strategy,
                            "reranking": rerank,
                            **ModelBasedReasoningEvaluator(judge).evaluate(query_results),
                        }
                    )

                if use_deepeval:
                    from evaluation.deepeval_rag import DeepEvalRAGEvaluator

                    deepeval_results.append(
                        {
                            "embedding_model": model_name,
                            "chunking": result["chunking"],
                            "retrieval_strategy": strategy,
                            "reranking": rerank,
                            **DeepEvalRAGEvaluator().evaluate(
                                zip(dataset.queries, query_documents)
                            ),
                        }
                    )

    maximum_k = str(max(selected_ks))
    ranked_retrieval = sorted(
        retrieval_results,
        key=lambda item: (
            item["metrics"][maximum_k][f"ndcg@{maximum_k}"],
            item["metrics"][maximum_k][f"mrr@{maximum_k}"],
            -item["latency_ms"]["mean"],
        ),
        reverse=True,
    )
    ranked_embeddings = sorted(
        embedding_results,
        key=lambda item: (
            item["labeled_semantic_similarity"]["mean_reciprocal_rank"],
            item["labeled_semantic_similarity"]["relevance_margin"]
            if item["labeled_semantic_similarity"]["relevance_margin"] is not None
            else float("-inf"),
            -item["document_embedding_latency_ms"],
        ),
        reverse=True,
    )
    report = {
        "schema_version": 1,
        "dataset_fingerprint": dataset.fingerprint,
        "dataset_query_count": len(dataset.queries),
        "dataset_document_count": len(dataset.documents),
        "relevance_field": dataset.relevance_field,
        "evaluation_configuration": {
            "models": selected_models,
            "k_values": selected_ks,
            "strategies": selected_strategies,
            "reranking": rerank,
            "chunking": [
                (
                    {"size": config[0], "overlap": config[1]}
                    if config is not None
                    else "dataset documents treated as chunks"
                )
                for config in selected_chunking
            ],
        },
        "embedding_results": embedding_results,
        "retrieval_results": retrieval_results,
        "model_based_reasoning_results": judge_results,
        "deepeval_results": deepeval_results,
        "recommendations": {
            "best_embedding_on_labeled_ranking": (
                ranked_embeddings[0] if ranked_embeddings else None
            ),
            "best_measured_retrieval_configuration": (
                ranked_retrieval[0] if ranked_retrieval else None
            ),
            "selection_rule": (
                f"Highest NDCG@{maximum_k}, then MRR@{maximum_k}, then lower measured "
                "mean retrieval latency. Results apply only to this labeled dataset."
            ),
        },
    }
    return report


def _print_summary(report: dict[str, Any]) -> None:
    print("Embedding comparisons")
    print("model | dim | doc ms | chunks/s | labeled MRR | relevance margin")
    for result in report["embedding_results"]:
        similarity = result["labeled_semantic_similarity"]
        print(
            f"{result['model_name']} | {result['embedding_dimension']} | "
            f"{result['document_embedding_latency_ms']:.2f} | "
            f"{result['chunks_per_second']} | "
            f"{similarity['mean_reciprocal_rank']:.4f} | "
            f"{similarity['relevance_margin']}"
        )
    print("\nRetrieval comparisons")
    print("model | strategy | chunking | K | recall | precision | MRR | NDCG | latency ms")
    for result in report["retrieval_results"]:
        maximum_k = str(max(result["k_values"]))
        metrics = result["metrics"][maximum_k]
        print(
            f"{result['embedding_model']} | {result['retrieval_strategy']} | "
            f"{result['chunking']} | {maximum_k} | "
            f"{metrics[f'recall@{maximum_k}']:.4f} | "
            f"{metrics[f'precision@{maximum_k}']:.4f} | "
            f"{metrics[f'mrr@{maximum_k}']:.4f} | "
            f"{metrics[f'ndcg@{maximum_k}']:.4f} | "
            f"{result['latency_ms']['mean']:.2f}"
        )
    recommended = report["recommendations"]["best_measured_retrieval_configuration"]
    if recommended:
        print(
            "\nRecommended measured retrieval configuration: "
            f"{recommended['embedding_model']} / {recommended['retrieval_strategy']} "
            f"(NDCG@{max(recommended['k_values'])} ranking)"
        )


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Compare embedding and Qdrant retrieval configurations.")
    parser.add_argument("--dataset", required=True, help="Path to labeled evaluation JSON")
    parser.add_argument("--models", nargs="+", help="SentenceTransformer model names")
    parser.add_argument("--k", nargs="+", type=int, default=[1, 3, 5, 10, 20])
    parser.add_argument("--strategies", nargs="+", choices=["dense", "hybrid"], default=["dense", "hybrid"])
    parser.add_argument(
        "--chunking",
        nargs="+",
        type=_parse_chunking,
        default=[(settings.chunk_size, settings.chunk_overlap)],
        metavar="SIZE:OVERLAP|none",
    )
    parser.add_argument("--rerank", action="store_true", help="Include the configured cross-encoder reranker")
    parser.add_argument("--judge", action="store_true", help="Add optional OpenRouter LLM-as-a-Judge evaluation")
    parser.add_argument(
        "--deepeval",
        action="store_true",
        help="Run DeepEval ContextualRelevancy, ContextualPrecision, and ContextualRecall",
    )
    parser.add_argument("--output", type=Path, help="Write the complete structured report as JSON")
    args = parser.parse_args()

    report = run_evaluation(
        args.dataset,
        model_names=args.models,
        k_values=args.k,
        strategies=args.strategies,
        chunking_configs=args.chunking,
        rerank=args.rerank,
        use_judge=args.judge,
        use_deepeval=args.deepeval,
    )
    _print_summary(report)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        print(f"\nStructured report written to {args.output}")


if __name__ == "__main__":
    main()
