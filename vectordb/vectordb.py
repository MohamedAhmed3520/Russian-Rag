from rag.embeddings import EmbeddingModel
import json
from pathlib import Path

import numpy as np
from langchain_core.documents import Document

class VectorDB:
    def __init__(self, embedding_model: EmbeddingModel, dimension: int | None = None):
        self.embedding_model = embedding_model
        self.dimension = dimension or embedding_model.dimension
        self.documents: list[Document] = []
        self.vectors: np.ndarray | None = None
        self.model_name = embedding_model.model_name

    def add_documents(self, documents: list[Document]):
        if not documents:
            return
        embeddings = np.asarray(self.embedding_model.embed_documents(documents), dtype="float32")
        if embeddings.shape[1] != self.dimension:
            raise ValueError(f"Embedding dimension {embeddings.shape[1]} does not match {self.dimension}")
        if self.vectors is None:
            self.vectors = embeddings
        else:
            self.vectors = np.vstack([self.vectors, embeddings])
        self.documents.extend(documents)

    def search(self, query: str, top_k: int = 5) -> list[Document]:
        if self.vectors is None or not self.documents:
            return []
        query_embedding = np.asarray(self.embedding_model.embed_query(query), dtype="float32")
        if query_embedding.shape[0] != self.dimension:
            raise ValueError(f"Query embedding dimension {query_embedding.shape[0]} does not match {self.dimension}")
        scores = self.vectors @ query_embedding
        indices = np.argsort(-scores)[:max(1, top_k)]
        return [self.documents[int(i)] for i in indices]

    def search_with_scores(self, query: str, top_k: int = 5) -> list[tuple[Document, float]]:
        if self.vectors is None or not self.documents:
            return []
        query_embedding = np.asarray(self.embedding_model.embed_query(query), dtype="float32")
        scores = self.vectors @ query_embedding
        indices = np.argsort(-scores)[:max(1, top_k)]
        return [(self.documents[int(i)], float(scores[int(i)])) for i in indices]

    def save_index(self, index_path: str) -> None:
        path = Path(index_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(path.with_suffix(".vectors.npy")), self.vectors if self.vectors is not None else np.empty((0, self.dimension)))
        payload = {
            "model_name": self.model_name,
            "dimension": self.dimension,
            "documents": [
                {"page_content": doc.page_content, "metadata": doc.metadata}
                for doc in self.documents
            ],
        }
        path.with_suffix(".json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def load_index(self, index_path: str) -> bool:
        path = Path(index_path)
        json_path = path.with_suffix(".json")
        vectors_path = path.with_suffix(".vectors.npy")
        if not json_path.exists() or not vectors_path.exists():
            return False
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        if payload.get("model_name") != self.model_name:
            raise ValueError("Index was built with a different embedding model; re-index required")
        if int(payload.get("dimension", 0)) != self.dimension:
            raise ValueError("Index embedding dimension differs from the configured model")
        self.documents = [
            Document(page_content=item["page_content"], metadata=item.get("metadata", {}))
            for item in payload["documents"]
        ]
        self.vectors = np.load(vectors_path)
        return True