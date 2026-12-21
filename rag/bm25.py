from rank_bm25 import BM25Okapi
from langchain_core.documents import Document
import re
import unicodedata


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text).lower()
    return re.findall(r"[^\W\d_]+(?:-[^\W\d_]+)*|\d+", text, flags=re.UNICODE)

class BM25:
    def __init__(self, documents: list[Document]):
        self.documents = documents
        corpus = [tokenize(doc.page_content) for doc in documents]
        self.bm25 = BM25Okapi(corpus) if documents and any(corpus) else None

    def get_scores(self, query: str) -> list[float]:
        if self.bm25 is None:
            return [0.0] * len(self.documents)
        return [float(score) for score in self.bm25.get_scores(tokenize(query))]

    def get_relevant_documents(self, query: str, top_k: int = 5) -> list[Document]:
        scores = self.get_scores(query)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [self.documents[i] for i in top_indices if scores[i] > 0]
    