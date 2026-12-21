import os
import csv
import json
from pathlib import Path

from langchain_core.documents import Document

SUPPORTED_SUFFIXES = {".txt", ".md", ".markdown", ".csv", ".json", ".pdf", ".html", ".htm", ".docx"}

def _text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")

def _pdf_file(path: Path) -> list[Document]:
    try:
        from pypdf import PdfReader
    except ModuleNotFoundError as exc:
        raise RuntimeError("pypdf is required to load PDF files") from exc
    reader = PdfReader(str(path))
    documents = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            documents.append(Document(page_content=text, metadata={"source": str(path), "file_name": path.name, "page": page_number}))
    return documents

def _csv_file(path: Path) -> list[Document]:
    documents = []
    with path.open("r", encoding="utf-8-sig", newline="", errors="replace") as handle:
        reader = csv.DictReader(handle)
        for row_number, row in enumerate(reader, start=1):
            text = "\n".join(f"{key}: {value}" for key, value in row.items() if value is not None)
            if text.strip():
                documents.append(Document(page_content=text, metadata={"source": str(path), "file_name": path.name, "row": row_number}))
    return documents

def _json_file(path: Path) -> list[Document]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload if isinstance(payload, list) else [payload]
    return [
        Document(page_content=json.dumps(record, ensure_ascii=False), metadata={"source": str(path), "file_name": path.name, "record": index})
        for index, record in enumerate(records, start=1)
    ]

def _html_file(path: Path) -> list[Document]:
    try:
        from bs4 import BeautifulSoup
    except ModuleNotFoundError as exc:
        raise RuntimeError("beautifulsoup4 is required to load HTML files") from exc
    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="replace"), "html.parser")
    text = "\n".join(line.strip() for line in soup.get_text("\n").splitlines() if line.strip())
    return [Document(page_content=text, metadata={"source": str(path), "file_name": path.name})] if text else []

def _docx_file(path: Path) -> list[Document]:
    try:
        from docx import Document as DocxDocument
    except ModuleNotFoundError as exc:
        raise RuntimeError("python-docx is required to load DOCX files") from exc
    parsed = DocxDocument(str(path))
    text = "\n".join(paragraph.text for paragraph in parsed.paragraphs if paragraph.text.strip())
    return [Document(page_content=text, metadata={"source": str(path), "file_name": path.name})] if text else []

class Loader:
    def __init__(self, file_path: str | os.PathLike[str]):
        self.file_path = Path(file_path)

    def load(self) -> list[Document]:
        if not self.file_path.exists():
            raise FileNotFoundError(self.file_path)
        suffix = self.file_path.suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            raise ValueError(f"Unsupported file type: {suffix}")
        if suffix == ".pdf":
            return _pdf_file(self.file_path)
        if suffix == ".csv":
            return _csv_file(self.file_path)
        if suffix == ".json":
            return _json_file(self.file_path)
        if suffix in {".html", ".htm"}:
            return _html_file(self.file_path)
        if suffix == ".docx":
            return _docx_file(self.file_path)
        text = _text_file(self.file_path)
        return [Document(page_content=text, metadata={"source": str(self.file_path), "file_name": self.file_path.name})] if text.strip() else []

    def load_directory(self) -> list[Document]:
        if not self.file_path.is_dir():
            return self.load()
        documents: list[Document] = []
        for path in sorted(self.file_path.rglob("*")):
            if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
                try:
                    documents.extend(Loader(path).load())
                except Exception as exc:
                    print(f"[loader] Skipping {path}: {exc}")
        return documents