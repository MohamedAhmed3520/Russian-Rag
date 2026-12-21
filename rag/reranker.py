import logging
from langchain_core.documents import Document
try:
    from sentence_transformers import CrossEncoder
except ModuleNotFoundError:
    CrossEncoder = None

logger = logging.getLogger(__name__)

class Reranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3"):
        self.model_name = model_name
        self.model = None
        if CrossEncoder is not None:
            try:
                self.model = CrossEncoder(model_name)
            except Exception as exc:
                logger.warning("Could not load reranker %s: %s", model_name, exc)

    def rerank(self, query: str, documents: list[Document]) -> list[Document]:
        if not documents:
            return []
        if self.model is None:
            return documents
        try:
            scores = self.model.predict([(query, doc.page_content) for doc in documents])
            ranked_docs = sorted(zip(documents, scores), key=lambda x: x[1], reverse=True)
            return [doc for doc, _ in ranked_docs]
        except Exception as exc:
            logger.warning("Reranking failed; returning retrieval order: %s", exc)
            return documents

    def add_documents(self, documents: list[Document]):
        return None