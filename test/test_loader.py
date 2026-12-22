import json

from rag.loader import Loader


def test_text_loader_returns_langchain_document_with_source_metadata(tmp_path):
    source = tmp_path / "lesson.txt"
    source.write_text("Привет, мир!", encoding="utf-8")

    documents = Loader(source).load()

    assert len(documents) == 1
    assert documents[0].page_content == "Привет, мир!"
    assert documents[0].metadata["source"] == str(source)
    assert documents[0].metadata["file_name"] == "lesson.txt"


def test_json_loader_keeps_records_and_record_metadata(tmp_path):
    source = tmp_path / "lesson.json"
    source.write_text(json.dumps([{"word": "дом"}, {"word": "мир"}]), encoding="utf-8")

    documents = Loader(source).load()

    assert [document.metadata["record"] for document in documents] == [1, 2]
    assert json.loads(documents[0].page_content) == {"word": "дом"}


def test_csv_and_html_use_langchain_loaders(tmp_path):
    csv_path = tmp_path / "lesson.csv"
    csv_path.write_text("word,meaning\nдом,house\n", encoding="utf-8")
    html_path = tmp_path / "lesson.html"
    html_path.write_text("<html><body><h1>дом</h1></body></html>", encoding="utf-8")

    csv_documents = Loader(csv_path).load()
    html_documents = Loader(html_path).load()

    assert "word: дом" in csv_documents[0].page_content
    assert csv_documents[0].metadata["source"] == str(csv_path)
    assert "дом" in html_documents[0].page_content
    assert html_documents[0].metadata["source"] == str(html_path)


def test_pdf_loader_normalizes_langchain_page_numbers(tmp_path, monkeypatch):
    from langchain_core.documents import Document
    import rag.loader as loader

    source = tmp_path / "lesson.pdf"
    source.write_bytes(b"%PDF test")
    monkeypatch.setattr(
        loader,
        "PyPDFLoader",
        lambda _: type(
            "FakePDFLoader",
            (),
            {
                "load": lambda self: [
                    Document(page_content="Page content", metadata={"source": "input", "page": 0})
                ]
            },
        )(),
    )

    documents = Loader(source).load()

    assert documents[0].metadata["page"] == 1
    assert documents[0].metadata["source"] == str(source)
