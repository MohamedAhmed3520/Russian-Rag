from typing import Any, Callable, Iterable

from langchain_core.documents import Document

from evaluation.dataset import EvaluationQuery
from evaluation.embedding import evaluate_embeddings
from evaluation.model_reasoning import ModelBasedReasoningEvaluator
from evaluation.retrieval import evaluate_retrieval


class DeepEval:
    """Evaluation facade with legacy lexical proxies and labeled RAG metrics."""

    def __init__(self, model: Any | None = None):
        self.model = model

    def evaluate(self, query: str, documents: list[Any], answer: str = "") -> dict[str, Any]:
        query_terms = {term.lower() for term in query.replace("?", " ").split() if len(term) > 2}
        evidence = " ".join(
            getattr(document, "page_content", str(document)).lower()
            for document in documents
        )
        answer_terms = {term.lower() for term in answer.replace("?", " ").split() if len(term) > 2}
        query_coverage = (
            sum(term in evidence for term in query_terms) / len(query_terms)
            if query_terms
            else 0.0
        )
        grounded_terms = (
            sum(term in evidence for term in answer_terms) / len(answer_terms)
            if answer_terms
            else 0.0
        )
        return {
            "retrieval_query_coverage": round(query_coverage, 4),
            "answer_groundedness_proxy": round(grounded_terms, 4),
            "retrieved_document_count": len(documents),
        }

    def evaluate_retrieval(
        self,
        queries: Iterable[EvaluationQuery],
        retrieve: Callable[[str, int], list[Document]],
        relevance_field: str = "document_id",
        k_values: Iterable[int] = (1, 3, 5, 10, 20),
    ) -> dict[str, Any]:
        return evaluate_retrieval(queries, retrieve, relevance_field, k_values)

    def evaluate_embeddings(
        self,
        model: Any,
        documents: list[Document],
        queries: Iterable[EvaluationQuery],
        relevance_field: str = "document_id",
    ) -> dict[str, Any]:
        return evaluate_embeddings(model, documents, queries, relevance_field)

    def evaluate_model_reasoning(
        self,
        judge: Callable[[str, list[Document]], dict[str, Any]],
        query_results: Iterable[tuple[EvaluationQuery, list[Document]]],
    ) -> dict[str, Any]:
        return ModelBasedReasoningEvaluator(judge).evaluate(query_results)

    def evaluate_with_deepeval(
        self,
        query_results: Iterable[tuple[EvaluationQuery, list[Document]]],
        model: Any | None = None,
        metric_types: dict[str, Any] | None = None,
        test_case_type: Any | None = None,
    ) -> dict[str, Any]:
        from evaluation.deepeval_rag import DeepEvalRAGEvaluator

        evaluator_options: dict[str, Any] = {"model": model}
        if metric_types is not None:
            evaluator_options["metric_types"] = metric_types
        if test_case_type is not None:
            evaluator_options["test_case_type"] = test_case_type
        return DeepEvalRAGEvaluator(**evaluator_options).evaluate(query_results)
    