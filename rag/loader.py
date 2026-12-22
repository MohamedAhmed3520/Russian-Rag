import json
import logging
import os
from pathlib import Path

from langchain_community.document_loaders import (
    BSHTMLLoader,
    CSVLoader,
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_core.documents import Document


SUPPORTED_SUFFIXES = {
    ".txt",
    ".md",
    ".markdown",
    ".csv",
    ".json",
    ".pdf",
    ".html",
    ".htm",
    ".docx",
}
logger = logging.getLogger(__name__)


def _with_file_metadata(documents: list[Document], path: Path) -> list[Document]:
    for document in documents:
        metadata = dict(document.metadata or {})
        metadata["source"] = str(path)
        metadata["file_name"] = path.name
        if "page" in metadata:
            metadata["page"] = int(metadata["page"]) + 1
        document.metadata = metadata
    return documents


def _text_file(path: Path) -> list[Document]:
    documents = TextLoader(
        str(path),
        encoding="utf-8",
        autodetect_encoding=True,
    ).load()
    return _with_file_metadata(
        [document for document in documents if document.page_content.strip()],
        path,
    )


def _pdf_file(path: Path) -> list[Document]:
    documents = PyPDFLoader(str(path)).load()
    return _with_file_metadata(
        [document for document in documents if document.page_content.strip()],
        path,
    )


def _csv_file(path: Path) -> list[Document]:
    documents = CSVLoader(str(path), encoding="utf-8-sig").load()
    return _with_file_metadata(
        [document for document in documents if document.page_content.strip()],
        path,
    )


def _json_file(path: Path) -> list[Document]:
    source_documents = TextLoader(str(path), encoding="utf-8").load()
    payload = json.loads(source_documents[0].page_content)
    records = payload if isinstance(payload, list) else [payload]
    return [
        Document(
            page_content=json.dumps(record, ensure_ascii=False),
            metadata={"source": str(path), "file_name": path.name, "record": index},
        )
        for index, record in enumerate(records, start=1)
        if record is not None
    ]


def _html_file(path: Path) -> list[Document]:
    documents = BSHTMLLoader(str(path), open_encoding="utf-8").load()
    return _with_file_metadata(
        [document for document in documents if document.page_content.strip()],
        path,
    )


def _docx_file(path: Path) -> list[Document]:
    documents = Docx2txtLoader(str(path)).load()
    return _with_file_metadata(
        [document for document in documents if document.page_content.strip()],
        path,
    )


class Loader:
    def __init__(self, file_path: str | os.PathLike[str]):
        self.file_path = Path(file_path)

    def load(self) -> list[Document]:
        if not self.file_path.exists():
            raise FileNotFoundError(self.file_path)
        suffix = self.file_path.suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            raise ValueError(f"Unsupported file type: {suffix}")
        loaders = {
            ".pdf": _pdf_file,
            ".csv": _csv_file,
            ".json": _json_file,
            ".html": _html_file,
            ".htm": _html_file,
            ".docx": _docx_file,
        }
        return loaders.get(suffix, _text_file)(self.file_path)

    def load_directory(self) -> list[Document]:
        if not self.file_path.is_dir():
            return self.load()
        documents: list[Document] = []
        for path in sorted(self.file_path.rglob("*")):
            if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
                try:
                    documents.extend(Loader(path).load())
                except Exception:
                    logger.exception("Unable to load document %s", path)
        return documents
