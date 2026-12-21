from typing import Any, Iterable


class DeepEval:
    """Dependency-free baseline evaluator for retrieval and groundedness checks."""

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
    