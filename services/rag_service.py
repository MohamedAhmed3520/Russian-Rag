from typing import Any

from langchain_core.documents import Document

from rag.citation import CitationBuilder


class RAGService:
    def __init__(self, pipeline: Any) -> None:
        self.pipeline = pipeline
        self.citation_builder = CitationBuilder()

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        cefr_level: str = "A1",
        metadata_filter: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        documents = self.pipeline.retriever.retrieve(
            query,
            top_k=top_k,
            metadata_filter=metadata_filter,
        )
        if getattr(self.pipeline.settings, "use_reranker", False):
            documents = self.pipeline.reranker.rerank(query, documents)
        citations = self.citation_builder.build_citations(documents)
        context = "\n\n".join(
            f"[Source {index}: {document.metadata.get('source', 'unknown')}, "
            f"chunk {document.metadata.get('chunk_index', 0) + 1}]"
            f"\n{document.page_content}"
            for index, document in enumerate(documents, start=1)
        )
        return {
            "documents": documents,
            "citations": citations,
            "context": context,
            "cefr_level": cefr_level,
        }
