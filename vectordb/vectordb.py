from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
import uuid

from langchain_core.documents import Document
from qdrant_client import QdrantClient, models

from config import ROOT_DIR, get_settings


@lru_cache(maxsize=8)
def _client_for(url: str, api_key: str) -> QdrantClient:
    if urlparse(url).scheme in {"http", "https"}:
        return QdrantClient(url=url, api_key=api_key or None)

    storage_path = Path(url)
    if not storage_path.is_absolute():
        storage_path = ROOT_DIR / storage_path
    storage_path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(storage_path))


class VectorDB:
    """Persistent Qdrant vector storage for LangChain documents."""

    def __init__(
        self,
        embedding_model: Any,
        dimension: int | None = None,
        collection_name: str | None = None,
        client: QdrantClient | None = None,
        corpus_id: str = "default",
    ) -> None:
        settings = get_settings()
        self.embedding_model = embedding_model
        self.dimension = (
            int(embedding_model.dimension) if dimension is None else dimension
        )
        if self.dimension <= 0:
            raise ValueError("Embedding dimension must be a positive integer")
        self.model_name = str(getattr(embedding_model, "model_name", "unknown"))
        self.collection_name = collection_name or settings.qdrant_collection_name
        if not settings.qdrant_url.strip():
            raise ValueError("QDRANT_URL must not be empty")
        if not self.collection_name.strip():
            raise ValueError("QDRANT_COLLECTION_NAME must not be empty")
        self.corpus_id = corpus_id
        self.client = client or _client_for(settings.qdrant_url, settings.qdrant_api_key)
        self._ensure_collection()

    @staticmethod
    def _metadata(document: Document) -> dict[str, Any]:
        metadata = document.metadata or {}
        return json.loads(json.dumps(metadata, ensure_ascii=False, default=str, allow_nan=False))

    @classmethod
    def point_id_for_document(
        cls,
        document: Document,
        corpus_id: str = "default",
        model_name: str = "unknown",
    ) -> str:
        identity = json.dumps(
            {
                "corpus_id": corpus_id,
                "model_name": model_name,
                "page_content": document.page_content,
                "metadata": cls._metadata(document),
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return str(uuid.UUID(hex=hashlib.sha256(identity.encode("utf-8")).hexdigest()[:32]))

    def _ensure_collection(self) -> None:
        try:
            exists = self.client.collection_exists(self.collection_name)
            if not exists:
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=self.dimension,
                        distance=models.Distance.COSINE,
                    ),
                )
                return
            collection = self.client.get_collection(self.collection_name)
        except Exception as exc:
            raise RuntimeError(
                f"Unable to connect to Qdrant collection '{self.collection_name}'. "
                "Check QDRANT_URL, QDRANT_API_KEY, and Qdrant availability."
            ) from exc

        vectors = collection.config.params.vectors
        if isinstance(vectors, dict):
            vectors = vectors.get("")
        existing_dimension = getattr(vectors, "size", None)
        existing_distance = getattr(vectors, "distance", None)
        if existing_dimension != self.dimension:
            raise ValueError(
                f"Qdrant collection '{self.collection_name}' uses dimension "
                f"{existing_dimension}; embedding model '{self.model_name}' requires "
                f"{self.dimension}. Configure a different QDRANT_COLLECTION_NAME."
            )
        if existing_distance != models.Distance.COSINE:
            raise ValueError(
                f"Qdrant collection '{self.collection_name}' must use cosine distance."
            )

    def add_documents(
        self,
        documents: list[Document],
        corpus_id: str | None = None,
    ) -> None:
        if not documents:
            return
        scope = corpus_id or self.corpus_id
        embeddings = self.embedding_model.embed_documents(documents)
        if len(embeddings) != len(documents):
            raise ValueError("Embedding model returned a different number of vectors than documents")

        points: list[models.PointStruct] = []
        for document, embedding in zip(documents, embeddings):
            vector = [float(value) for value in embedding]
            if len(vector) != self.dimension:
                raise ValueError(
                    f"Embedding dimension {len(vector)} does not match configured dimension {self.dimension}"
                )
            metadata = self._metadata(document)
            content_digest = hashlib.sha256(document.page_content.encode("utf-8")).hexdigest()
            document_id = str(metadata.get("document_id") or metadata.get("source") or content_digest)
            chunk_id = str(metadata.get("chunk_id") or content_digest[:16])
            points.append(
                models.PointStruct(
                    id=self.point_id_for_document(document, scope, self.model_name),
                    vector=vector,
                    payload={
                        "page_content": document.page_content,
                        "metadata": metadata,
                        "document_id": document_id,
                        "chunk_id": chunk_id,
                        "corpus_id": scope,
                        "embedding_model": self.model_name,
                    },
                )
            )
        try:
            self.client.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Unable to store documents in Qdrant collection '{self.collection_name}'."
            ) from exc

    def search(
        self,
        query: str,
        top_k: int = 5,
        metadata_filter: dict[str, Any] | None = None,
        corpus_id: str | None = None,
    ) -> list[Document]:
        return [
            document
            for document, _ in self.search_with_scores(
                query,
                top_k=top_k,
                metadata_filter=metadata_filter,
                corpus_id=corpus_id,
            )
        ]

    def search_with_scores(
        self,
        query: str,
        top_k: int = 5,
        metadata_filter: dict[str, Any] | None = None,
        corpus_id: str | None = None,
    ) -> list[tuple[Document, float]]:
        if top_k <= 0:
            return []
        query_vector = [float(value) for value in self.embedding_model.embed_query(query)]
        if len(query_vector) != self.dimension:
            raise ValueError(
                f"Query embedding dimension {len(query_vector)} does not match configured dimension {self.dimension}"
            )

        conditions = [
            models.FieldCondition(
                key="corpus_id",
                match=models.MatchValue(value=corpus_id or self.corpus_id),
            ),
            models.FieldCondition(
                key="embedding_model",
                match=models.MatchValue(value=self.model_name),
            ),
        ]
        for key, value in (metadata_filter or {}).items():
            if isinstance(value, (dict, list)) or value is None:
                raise ValueError(f"Metadata filter '{key}' must have a scalar value")
            conditions.append(
                models.FieldCondition(
                    key=f"metadata.{key}",
                    match=models.MatchValue(value=value),
                )
            )
        try:
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                query_filter=models.Filter(must=conditions),
                limit=top_k,
                with_payload=True,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Unable to search Qdrant collection '{self.collection_name}'."
            ) from exc

        results: list[tuple[Document, float]] = []
        for point in response.points:
            payload = point.payload or {}
            results.append(
                (
                    Document(
                        page_content=str(payload.get("page_content", "")),
                        metadata=dict(payload.get("metadata") or {}),
                    ),
                    float(point.score),
                )
            )
        return results
