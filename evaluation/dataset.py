from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

from langchain_core.documents import Document


@dataclass(frozen=True)
class EvaluationQuery:
    query: str
    relevant_ids: frozenset[str]
    expected_output: str | None = None
    actual_output: str | None = None


@dataclass(frozen=True)
class EvaluationDataset:
    documents: tuple[Document, ...]
    queries: tuple[EvaluationQuery, ...]
    relevance_field: str
    fingerprint: str


def load_dataset(path: str | Path) -> EvaluationDataset:
    source = Path(path)
    raw = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Evaluation dataset must be a JSON object")
    relevance_field = raw.get("relevance_field", "document_id")
    if not isinstance(relevance_field, str) or not relevance_field:
        raise ValueError("relevance_field must be a non-empty string")

    raw_documents = raw.get("documents")
    raw_queries = raw.get("queries")
    if not isinstance(raw_documents, list) or not raw_documents:
        raise ValueError("Evaluation dataset must contain a non-empty documents list")
    if not isinstance(raw_queries, list) or not raw_queries:
        raise ValueError("Evaluation dataset must contain a non-empty queries list")

    documents: list[Document] = []
    document_ids: set[str] = set()
    relevance_ids: set[str] = set()
    for index, item in enumerate(raw_documents):
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("text"), str)
            or not item["text"].strip()
        ):
            raise ValueError(f"documents[{index}] must contain non-empty string text")
        metadata: Any = item.get("metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError(f"documents[{index}].metadata must be an object")
        identifier = item.get("id", metadata.get("document_id"))
        if not isinstance(identifier, (str, int)) or not str(identifier):
            raise ValueError(f"documents[{index}] must have a non-empty id")
        identifier = str(identifier)
        if identifier in document_ids:
            raise ValueError(f"Duplicate evaluation document id: {identifier}")
        document_ids.add(identifier)
        metadata = dict(metadata)
        metadata.setdefault("document_id", identifier)
        relevance_id = metadata.get(relevance_field)
        if relevance_id is None and relevance_field == "chunk_id":
            relevance_id = metadata.get("document_id")
        relevance_ids.add(str(relevance_id if relevance_id is not None else identifier))
        documents.append(Document(page_content=item["text"], metadata=metadata))

    queries: list[EvaluationQuery] = []
    for index, item in enumerate(raw_queries):
        if not isinstance(item, dict) or not isinstance(item.get("query"), str) or not item["query"].strip():
            raise ValueError(f"queries[{index}] must contain a non-empty query")
        relevant = item.get("relevant_ids")
        if not isinstance(relevant, list) or not relevant:
            raise ValueError(f"queries[{index}].relevant_ids must be a non-empty list")
        relevant_ids = frozenset(str(value) for value in relevant)
        if not relevant_ids.issubset(relevance_ids):
            missing = sorted(relevant_ids - relevance_ids)
            raise ValueError(f"queries[{index}] references unknown document IDs: {missing}")
        expected_output = item.get("expected_output")
        actual_output = item.get("actual_output")
        if expected_output is not None and not isinstance(expected_output, str):
            raise ValueError(f"queries[{index}].expected_output must be a string")
        if actual_output is not None and not isinstance(actual_output, str):
            raise ValueError(f"queries[{index}].actual_output must be a string")
        queries.append(
            EvaluationQuery(
                item["query"].strip(),
                relevant_ids,
                expected_output=expected_output,
                actual_output=actual_output,
            )
        )

    serialized = json.dumps(raw, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    fingerprint = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    return EvaluationDataset(
        documents=tuple(documents),
        queries=tuple(queries),
        relevance_field=relevance_field,
        fingerprint=fingerprint,
    )
