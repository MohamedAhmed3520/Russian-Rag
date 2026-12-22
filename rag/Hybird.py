from typing import Any

from langchain_core.documents import Document

from config import get_settings
from rag.retriever import Retriever

class HybridRetriever(Retriever):
    def __init__(self, documents: list[Document], embedding_model: Any):
        self.settings = get_settings()
        super().__init__(documents, embedding_model, rrf_k=self.settings.rrf_k)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[Document]:
        return super().retrieve(
            query,
            top_k=top_k,
            metadata_filter=metadata_filter,
            use_bm25=self.settings.use_bm25,
            use_vector_db=self.settings.use_vector_db,
            similarity_threshold=self.settings.similarity_threshold,
        )