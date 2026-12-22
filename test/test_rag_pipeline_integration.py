import importlib
import sys
from types import ModuleType

from langchain_core.documents import Document


def test_pipeline_preserves_retrieval_citations_and_cefr_prompt(monkeypatch, tmp_path):
    monkeypatch.setenv("QDRANT_URL", str(tmp_path / "qdrant"))

    class FakeCrossEncoder:
        def __init__(self, model_name):
            self.model_name = model_name

        def predict(self, pairs):
            return [1.0 if "Дом" in passage else 0.0 for _, passage in pairs]

    sentence_transformers = ModuleType("sentence_transformers")
    sentence_transformers.SentenceTransformer = object
    sentence_transformers.CrossEncoder = FakeCrossEncoder
    monkeypatch.setitem(sys.modules, "sentence_transformers", sentence_transformers)

    pipeline_module = importlib.import_module("rag.pipeline")

    class FakeEmbeddingModel:
        model_name = "test-multilingual-embedding"
        dimension = 2

        def embed_documents(self, documents):
            return [
                [1.0, 0.0] if "Дом" in document.page_content else [0.0, 1.0]
                for document in documents
            ]

        def embed_query(self, query):
            return [1.0, 0.0]

    class FakeGenerator:
        last_system_prompt = ""

        def __init__(self):
            pass

        def generate(self, query, context, system_prompt):
            self.last_system_prompt = system_prompt
            return "Дом means house."

    monkeypatch.setattr(pipeline_module, "Generator", FakeGenerator)
    documents = [
        Document(page_content="Дом означает house.", metadata={"source": "lesson.txt"}),
        Document(page_content="Солнце светит.", metadata={"source": "weather.txt"}),
    ]
    pipeline = pipeline_module.RAGPipeline(
        documents=documents,
        embedding_model=FakeEmbeddingModel(),
    )

    result = pipeline.process_query("Что означает дом?", cefr_level="A1")

    assert result["answer"] == "Дом means house."
    assert result["documents"][0].metadata["source"] == "lesson.txt"
    assert result["citations"][0].source == "lesson.txt"
    assert "CEFR A1" in pipeline.answer_generator.last_system_prompt
