from __future__ import annotations

import asyncio
import json
import re
from typing import Any, Iterable

from deepeval.metrics import (
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
)
from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from config import get_settings
from evaluation.dataset import EvaluationQuery
from rag.generator import OpenRouterClient


class OpenRouterDeepEvalModel(DeepEvalBaseLLM):
    """DeepEval-compatible LLM judge backed by the configured OpenRouter model."""

    def __init__(self) -> None:
        self.client = OpenRouterClient()

    def load_model(self) -> OpenRouterClient:
        return self.client

    def get_model_name(self) -> str:
        return get_settings().openrouter_model

    def generate(
        self,
        prompt: str,
        schema: type[BaseModel] | None = None,
    ) -> str | BaseModel:
        response = self.load_model().invoke([HumanMessage(content=prompt)])
        if schema is None:
            return response.content
        content = re.sub(
            r"^\s*```(?:json)?\s*|\s*```\s*$",
            "",
            response.content,
            flags=re.IGNORECASE,
        )
        return schema.model_validate(json.loads(content))

    async def a_generate(
        self,
        prompt: str,
        schema: type[BaseModel] | None = None,
    ) -> str | BaseModel:
        return await asyncio.to_thread(self.generate, prompt, schema)


class DeepEvalRAGEvaluator:
    """Runs DeepEval's LLM-judged RAG metrics on actual retrieved chunks."""

    def __init__(
        self,
        model: Any | None = None,
        metric_types: dict[str, Any] | None = None,
        test_case_type: Any = LLMTestCase,
    ) -> None:
        self.model = model or OpenRouterDeepEvalModel()
        self.test_case_type = test_case_type
        self.metric_types = metric_types or {
            "contextual_relevancy": ContextualRelevancyMetric,
            "contextual_precision": ContextualPrecisionMetric,
            "contextual_recall": ContextualRecallMetric,
        }

    def evaluate(
        self,
        query_results: Iterable[tuple[EvaluationQuery, list[Any]]],
    ) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        for query, documents in query_results:
            if not query.expected_output:
                raise ValueError(
                    "DeepEval's reference-based RAG metrics require expected_output "
                    "for every evaluation query."
                )
            test_case = self.test_case_type(
                input=query.query,
                actual_output=query.actual_output or query.expected_output,
                expected_output=query.expected_output,
                retrieval_context=[
                    str(getattr(document, "page_content", document))
                    for document in documents
                ],
            )
            row: dict[str, Any] = {
                "query": query.query,
                "actual_output_source": (
                    "dataset actual_output"
                    if query.actual_output
                    else "reference expected_output (retrieval-focused scoring)"
                ),
                "metrics": {},
            }
            for name, metric_type in self.metric_types.items():
                metric = metric_type(
                    model=self.model,
                    threshold=None,
                    include_reason=True,
                    async_mode=False,
                )
                metric.measure(test_case)
                if metric.score is None:
                    raise ValueError(f"DeepEval metric '{name}' returned no score")
                row["metrics"][name] = {
                    "score": float(metric.score),
                    "reason": str(metric.reason or ""),
                }
            rows.append(row)

        if not rows:
            raise ValueError("At least one retrieved query result is required for DeepEval")
        metric_names = list(self.metric_types)
        return {
            "library": "deepeval",
            "methodology": (
                "DeepEval ContextualRelevancy, ContextualPrecision, and "
                "ContextualRecall metrics using the configured OpenRouter LLM judge."
            ),
            "query_count": len(rows),
            "mean_scores": {
                name: sum(row["metrics"][name]["score"] for row in rows) / len(rows)
                for name in metric_names
            },
            "query_results": rows,
        }
