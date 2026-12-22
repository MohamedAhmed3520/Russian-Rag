from typing import Any
import hashlib

from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    def __init__(self, model_name: str = "intfloat/multilingual-e5-base") -> None:
        self.model_name = model_name
        self.client = SentenceTransformer(model_name)
        self.dimension = int(self.client.get_sentence_embedding_dimension())
        self._cache: dict[str, list[float]] = {}

    def _embed(self, text: str, prefix: str) -> list[float]:
        key = hashlib.sha256(f"{self.model_name}|{prefix}|{text}".encode("utf-8")).hexdigest()
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        needs_query_prefix = "e5-" in self.model_name.lower()
        value = text if not (needs_query_prefix and prefix) else f"{prefix}: {text}"
        vector = self.client.encode(value, normalize_embeddings=True, convert_to_numpy=True)
        result = [float(item) for item in vector.tolist()]
        self._cache[key] = result
        return result

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text, "query")

    def embed_documents(self, documents: list[Any]) -> list[list[float]]:
        return [self._embed(doc.page_content if hasattr(doc, "page_content") else str(doc), "passage") for doc in documents]

    def clear_cache(self) -> None:
        self._cache.clear()
