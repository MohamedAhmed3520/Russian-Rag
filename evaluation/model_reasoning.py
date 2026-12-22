from __future__ import annotations

import json
import re
from typing import Any, Callable, Iterable

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage

from evaluation.dataset import EvaluationQuery


Judge = Callable[[str, list[Document]], dict[str, Any]]


class ModelBasedReasoningEvaluator:
    """LLM-as-a-Judge evaluation; this is not Minimum Bayes Risk estimation."""

    def __init__(self, judge: Judge) -> None:
        self.judge = judge

    def evaluate(
        self,
        query_results: Iterable[tuple[EvaluationQuery, list[Document]]],
    ) -> dict[str, Any]:
        scores: list[dict[str, float]] = []
        failure_cases: list[dict[str, Any]] = []
        judged_queries: list[dict[str, Any]] = []

        for query, documents in query_results:
            assessment = self.judge(query.query, documents)
            relevance = self._score(assessment, "relevance")
            sufficiency = self._score(assessment, "sufficiency")
            explanation = assessment.get("explanation")
            if not isinstance(explanation, str) or not explanation.strip():
                raise ValueError("Judge response must include a non-empty explanation")
            chunk_assessments = assessment.get("chunk_assessments", [])
            if not isinstance(chunk_assessments, list):
                raise ValueError("Judge chunk_assessments must be a list")
            for chunk in chunk_assessments:
                if not isinstance(chunk, dict):
                    raise ValueError("Each judge chunk assessment must be an object")
                chunk_score = self._score(chunk, "relevance")
                if not isinstance(chunk.get("redundant"), bool):
                    raise ValueError("Each judge chunk assessment must include boolean redundant")
                if chunk_score <= 2 or chunk["redundant"]:
                    failure_cases.append(
                        {
                            "query": query.query,
                            "chunk_id": chunk.get("chunk_id"),
                            "relevance": chunk_score,
                            "redundant": chunk["redundant"],
                            "explanation": str(chunk.get("explanation", "")),
                        }
                    )
            row = {
                "query": query.query,
                "relevance": relevance,
                "sufficiency": sufficiency,
                "explanation": explanation.strip(),
                "chunk_assessments": chunk_assessments,
            }
            judged_queries.append(row)
            scores.append({"relevance": relevance, "sufficiency": sufficiency})
            if relevance <= 2 or sufficiency <= 2:
                failure_cases.append(
                    {
                        "query": query.query,
                        "failure": "Judge found irrelevant or insufficient context.",
                        "relevance": relevance,
                        "sufficiency": sufficiency,
                        "explanation": explanation.strip(),
                    }
                )

        if not scores:
            raise ValueError("At least one retrieval result is required for model-based evaluation")
        return {
            "methodology": (
                "LLM-as-a-Judge rubric scoring semantic relevance and answerability; "
                "not Minimum Bayes Risk (MBR)."
            ),
            "query_count": len(scores),
            "mean_relevance_1_to_5": sum(row["relevance"] for row in scores) / len(scores),
            "mean_sufficiency_1_to_5": sum(row["sufficiency"] for row in scores) / len(scores),
            "query_results": judged_queries,
            "failure_cases": failure_cases,
        }

    @staticmethod
    def _score(assessment: dict[str, Any], key: str) -> int:
        score = assessment.get(key)
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not 1 <= score <= 5:
            raise ValueError(f"Judge {key} score must be a number from 1 to 5")
        return int(score)


class OpenRouterRetrievalJudge:
    def __init__(self, client: Any) -> None:
        self.client = client

    def __call__(self, query: str, documents: list[Document]) -> dict[str, Any]:
        chunks = [
            {
                "chunk_id": str(
                    document.metadata.get("chunk_id")
                    or document.metadata.get("document_id")
                    or index
                ),
                "text": document.page_content,
            }
            for index, document in enumerate(documents, start=1)
        ]
        prompt = (
            "Evaluate retrieved context for a RAG system. Judge only the supplied query "
            "and chunks. Score overall semantic relevance and whether the context is "
            "sufficient to answer the query, each from 1 (poor) to 5 (excellent). "
            "For every chunk, score relevance from 1 to 5 and mark whether it is "
            "redundant with another chunk. Return only a JSON object with keys "
            "relevance, sufficiency, explanation, and chunk_assessments; each chunk "
            "assessment must contain chunk_id, relevance, redundant, explanation.\n\n"
            f"Query: {query}\nChunks: {json.dumps(chunks, ensure_ascii=False)}"
        )
        response = self.client.invoke(
            [
                SystemMessage(content="You are a careful retrieval evaluation judge."),
                HumanMessage(content=prompt),
            ]
        )
        content = getattr(response, "content", None)
        if not isinstance(content, str):
            raise ValueError("Judge model returned no text content")
        content = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", content, flags=re.IGNORECASE)
        result = json.loads(content)
        if not isinstance(result, dict):
            raise ValueError("Judge model response must be a JSON object")
        return result
