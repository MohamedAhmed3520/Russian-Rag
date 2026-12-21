from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import hashlib

class Splitter:
    def __init__(self, text: str, chunk_size: int = 900, chunk_overlap: int = 150):
        self.text = text
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_document(self) -> list[str]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", "! ", "? ", "; ", " ", ""],
        )
        return splitter.split_text(self.text)

class DocumentSplitter:
    def split_documents(self, documents: list[Document], chunk_size: int = 900, chunk_overlap: int = 150) -> list[Document]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", "! ", "? ", "; ", " ", ""],
        )
        chunks: list[Document] = []
        seen: set[str] = set()
        for document in documents:
            parts = splitter.split_text(document.page_content)
            for chunk_index, text in enumerate(parts):
                digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
                if digest in seen:
                    continue
                seen.add(digest)
                metadata = dict(document.metadata or {})
                metadata.update({"chunk_index": chunk_index, "chunk_count": len(parts), "chunk_id": digest[:16]})
                chunks.append(Document(page_content=text, metadata=metadata))
        return chunks