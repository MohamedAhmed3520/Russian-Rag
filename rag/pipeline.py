from typing import Any

from langchain_core.documents import Document

from config import get_settings
from rag.citation import CitationBuilder
from rag.embeddings import EmbeddingModel
from rag.generator import Generator
from rag.Hybird import HybridRetriever
from rag.reranker import Reranker
from rag.retriever import Retriever
from rag.splitter import DocumentSplitter
from rag.text_cleaner import TextCleaner
from rag.prompts import build_tutor_messages


class RAGPipeline:
    def __init__(self, documents: list[Document] | None = None, embedding_model: Any | None = None):
        self.documents = documents or []
        self.embedding_model = embedding_model or EmbeddingModel()
        self.settings = get_settings()
        self.text_cleaner = TextCleaner()
        self.document_splitter = DocumentSplitter()
        self.citation_builder = CitationBuilder()
        self.answer_generator = Generator()
        self.reranker = Reranker(self.settings.reranker_model)

        if self.settings.use_hybrid_retriever:
            self.retriever = HybridRetriever(self.documents, self.embedding_model)
        else:
            self.retriever = Retriever(self.documents, self.embedding_model)

    def add_documents(self, documents: list[Document]) -> None:
        chunks = self.document_splitter.split_documents(
            documents,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        self.documents.extend(chunks)
        self.retriever.add_documents(chunks)

    def process_query(
        self,
        query: str,
        top_k: int | None = None,
        cefr_level: str = "A1",
        metadata_filter: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        cleaned_query = self.text_cleaner.clean_text(query)
        if not cleaned_query:
            raise ValueError("Query must not be empty")
        relevant_documents = self.retriever.retrieve(
            cleaned_query,
            top_k if top_k is not None else self.settings.top_k,
            metadata_filter=metadata_filter,
        )
        if self.settings.use_reranker:
            relevant_documents = self.reranker.rerank(cleaned_query, relevant_documents)
        citations = self.citation_builder.build_citations(relevant_documents)
        context = "\n\n".join(
            f"[Source {index}: {document.metadata.get('source', 'unknown')}, chunk {document.metadata.get('chunk_index', 0) + 1}]"
            f"\n{document.page_content}"
            for index, document in enumerate(relevant_documents, start=1)
        )
        system_prompt, human_prompt = build_tutor_messages(cleaned_query, context, cefr_level)
        answer = self.answer_generator.generate(
            human_prompt,
            context,
            system_prompt,
        )
        return {"answer": answer, "citations": citations, "documents": relevant_documents}

    def answer_query(self, query: str, top_k: int = 5) -> str:
        return str(self.process_query(query, top_k=top_k)["answer"])