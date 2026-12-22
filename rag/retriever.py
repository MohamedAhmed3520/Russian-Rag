from typing import Any
from uuid import uuid4

from langchain_core.documents import Document

from rag.bm25 import BM25
from vectordb.vectordb import VectorDB


def _same_source(left: Document, right: Document) -> bool:
    return left.page_content.strip() == right.page_content.strip()


class Retriever:
    def __init__(
        self,
        documents: list[Document],
        embedding_model: Any,
        rrf_k: int = 60,
        corpus_id: str | None = None,
        collection_name: str | None = None,
    ):
        self.documents = list(documents)
        self.embedding_model = embedding_model
        self.rrf_k = rrf_k
        self.corpus_id = corpus_id or str(uuid4())
        self.bm25 = BM25(self.documents)
        self.vector_db = VectorDB(
            embedding_model,
            collection_name=collection_name,
            corpus_id=self.corpus_id,
        )
        self.vector_db.add_documents(self.documents, corpus_id=self.corpus_id)

    def _matches_filter(self, document: Document, metadata_filter: dict[str, Any] | None) -> bool:
        if not metadata_filter:
            return True
        metadata = document.metadata or {}
        return all(str(metadata.get(key)) == str(value) for key, value in metadata_filter.items())

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        metadata_filter: dict[str, Any] | None = None,
        similarity_threshold: float = 0.0,
        use_bm25: bool = True,
        use_vector_db: bool = True,
    ) -> list[Document]:
        if top_k <= 0:
            return []
        candidates: dict[int, float] = {}
        rank_start = 1

        if use_bm25:
            for rank, document in enumerate(self.bm25.get_relevant_documents(query, top_k * 4), rank_start):
                index = next((i for i, item in enumerate(self.documents) if item is document), None)
                if index is not None:
                    candidates[index] = candidates.get(index, 0.0) + 1.0 / (self.rrf_k + rank)

        if use_vector_db:
            point_indices = {
                self.vector_db.point_id_for_document(
                    document,
                    self.corpus_id,
                    self.vector_db.model_name,
                ): index
                for index, document in enumerate(self.documents)
            }
            for rank, (document, score) in enumerate(
                self.vector_db.search_with_scores(
                    query,
                    top_k * 4,
                    metadata_filter=metadata_filter,
                    corpus_id=self.corpus_id,
                ),
                rank_start,
            ):
                if score < similarity_threshold:
                    continue
                point_id = self.vector_db.point_id_for_document(
                    document,
                    self.corpus_id,
                    self.vector_db.model_name,
                )
                index = point_indices.get(point_id)
                if index is not None:
                    candidates[index] = candidates.get(index, 0.0) + 1.0 / (self.rrf_k + rank)

        ranked = sorted(candidates, key=lambda i: candidates[i], reverse=True)
        results: list[Document] = []
        for index in ranked:
            document = self.documents[index]
            if not self._matches_filter(document, metadata_filter):
                continue
            if any(_same_source(document, existing) for existing in results):
                continue
            results.append(document)
            if len(results) >= top_k:
                break
        return results

    def add_documents(self, documents: list[Document]) -> None:
        self.documents.extend(documents)
        self.bm25 = BM25(self.documents)
        self.vector_db.add_documents(documents, corpus_id=self.corpus_id)
