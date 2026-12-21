from langchain_core.documents import Document

from rag.bm25 import tokenize
from rag.splitter import DocumentSplitter
from rag.text_cleaner import TextCleaner
from rag.citation import CitationBuilder
from evaluation.deep_eval import DeepEval
from rag.prompts import TutorPrompt, build_tutor_messages
from rag.compressor import Compressor


def test_cleaner_preserves_russian():
    cleaner = TextCleaner()
    assert cleaner.clean_text("  Привет,\n  мир!  ") == "Привет,\n мир!"


def test_splitter_preserves_metadata_and_deduplicates():
    source = Document(page_content="Привет мир. " * 30, metadata={"source": "lesson.txt", "document_id": "lesson-1"})
    chunks = DocumentSplitter().split_documents([source], chunk_size=80, chunk_overlap=10)
    assert chunks
    assert all(chunk.metadata["source"] == "lesson.txt" for chunk in chunks)
    assert len({chunk.page_content for chunk in chunks}) == len(chunks)


def test_citations_source_tracking():
    document = Document(page_content="Слово «дом» означает «house».", metadata={"source": "lesson.md", "page": 2})
    citation = CitationBuilder().build([document])[0]
    assert citation.source == "lesson.md"
    assert citation.page == 2


def test_russian_bm25_tokenization():
    tokens = tokenize("Как сказать привет?")
    assert "как" in tokens
    assert "привет" in tokens


def test_baseline_evaluator_reports_retrieval_coverage():
    document = Document(page_content="Дом означает house.")
    metrics = DeepEval().evaluate("Что означает дом?", [document], "Дом означает house.")
    assert metrics["retrieved_document_count"] == 1
    assert metrics["retrieval_query_coverage"] >= 0.0


def test_tutor_prompt_contains_cefr_and_russian_tutor_rules():
    system_prompt = TutorPrompt("B1").system_prompt()
    assert "CEFR B1" in system_prompt
    assert "Never invent" in system_prompt


def test_build_tutor_messages_includes_evidence_and_request():
    system_prompt, human_prompt = build_tutor_messages("Что значит дом?", "дом — house", "A1")
    assert "CEFR A1" in system_prompt
    assert "дом — house" in human_prompt
    assert "Что значит дом?" in human_prompt


def test_compressor_preserves_metadata():
    document = Document(
        page_content="Дом означает house. " * 100,
        metadata={"source": "lesson.txt", "page": 3},
    )
    compressed = Compressor([document]).compress_documents()[0]
    assert len(compressed.page_content) <= 703
    assert compressed.metadata == document.metadata