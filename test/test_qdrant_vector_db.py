from langchain_core.documents import Document
from qdrant_client import QdrantClient
import pytest

from evaluation.dataset import EvaluationQuery
from evaluation.retrieval import evaluate_retrieval
from rag.retriever import Retriever
from vectordb.vectordb import VectorDB


class TinyEmbedding:
    model_name = "tiny-test-model"
    dimension = 2

    def embed_documents(self, documents):
        return [
            [1.0, 0.0] if "alpha" in document.page_content else [0.0, 1.0]
            for document in documents
        ]

    def embed_query(self, query):
        return [1.0, 0.0] if "alpha" in query else [0.0, 1.0]


class AlternateTinyEmbedding(TinyEmbedding):
    model_name = "alternate-tiny-test-model"

    def embed_documents(self, documents):
        return [[0.0, 1.0] for _ in documents]

    def embed_query(self, query):
        return [0.0, 1.0]


def test_qdrant_upsert_search_metadata_filter_and_duplicate_ids(tmp_path):
    storage_path = tmp_path / "qdrant"
    client = QdrantClient(path=str(storage_path))
    try:
        database = VectorDB(
            TinyEmbedding(),
            collection_name="vector_db_test",
            client=client,
            corpus_id="test-corpus",
        )
        documents = [
            Document(
                page_content="alpha passage",
                metadata={"document_id": "alpha", "language": "ru"},
            ),
            Document(
                page_content="beta passage",
                metadata={"document_id": "beta", "language": "en"},
            ),
        ]
        database.add_documents(documents)
        database.add_documents(documents)
        alternate_database = VectorDB(
            AlternateTinyEmbedding(),
            collection_name="vector_db_test",
            client=client,
            corpus_id="test-corpus",
        )
        alternate_database.add_documents(documents)

        found = database.search("alpha query", top_k=2, metadata_filter={"language": "ru"})

        assert [document.metadata["document_id"] for document in found] == ["alpha"]
        assert client.count("vector_db_test", exact=True).count == 4
        client.close()
        client = QdrantClient(path=str(storage_path))
        persisted = VectorDB(
            TinyEmbedding(),
            collection_name="vector_db_test",
            client=client,
            corpus_id="test-corpus",
        )
        assert [document.metadata["document_id"] for document in persisted.search("alpha query", 1)] == ["alpha"]
    finally:
        client.close()


def test_qdrant_creates_missing_collection_and_validates_dimension(tmp_path):
    client = QdrantClient(path=str(tmp_path / "qdrant"))
    try:
        VectorDB(TinyEmbedding(), collection_name="dimension_test", client=client)

        with pytest.raises(ValueError, match="uses dimension 2"):
            VectorDB(TinyEmbedding(), dimension=3, collection_name="dimension_test", client=client)
    finally:
        client.close()


def test_labeled_retrieval_metrics_use_live_qdrant_results(monkeypatch):
    import vectordb.vectordb as vectordb_module

    client = QdrantClient(":memory:")
    monkeypatch.setattr(vectordb_module, "_client_for", lambda *_: client)
    documents = [
        Document(page_content="alpha means first", metadata={"document_id": "alpha"}),
        Document(page_content="beta means second", metadata={"document_id": "beta"}),
    ]
    try:
        retriever = Retriever(
            documents,
            TinyEmbedding(),
            corpus_id="retrieval-test",
            collection_name="retrieval_metrics_test",
        )
        report = evaluate_retrieval(
            [EvaluationQuery("alpha query", frozenset({"alpha"}))],
            lambda query, top_k: retriever.retrieve(
                query,
                top_k=top_k,
                use_bm25=False,
                use_vector_db=True,
            ),
            "document_id",
            [1, 3],
        )

        assert report["metrics"]["1"]["recall@1"] == 1.0
        assert report["metrics"]["1"]["ndcg@1"] == 1.0
        assert report["failure_cases"] == []
    finally:
        client.close()
