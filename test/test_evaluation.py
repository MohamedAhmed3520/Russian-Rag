import json

from langchain_core.documents import Document

from evaluation.dataset import EvaluationQuery, load_dataset
from evaluation.deep_eval import DeepEval
from evaluation.deepeval_rag import DeepEvalRAGEvaluator, OpenRouterDeepEvalModel
from evaluation.embedding import evaluate_embeddings
from evaluation.model_reasoning import ModelBasedReasoningEvaluator
from evaluation.retrieval import evaluate_retrieval
from rag.generator import SimpleResponse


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


def test_dataset_loads_ids_and_rejects_unknown_relevance(tmp_path):
    path = tmp_path / "eval.json"
    path.write_text(
        json.dumps(
            {
                "relevance_field": "document_id",
                "documents": [{"id": "a", "text": "alpha"}],
                "queries": [{"query": "alpha?", "relevant_ids": ["a"]}],
            }
        ),
        encoding="utf-8",
    )

    dataset = load_dataset(path)

    assert dataset.queries[0].relevant_ids == frozenset({"a"})
    assert dataset.documents[0].metadata["document_id"] == "a"


def test_labeled_embedding_evaluation_reports_dimension_storage_and_ranking():
    documents = [
        Document(page_content="alpha", metadata={"document_id": "a"}),
        Document(page_content="beta", metadata={"document_id": "b"}),
    ]
    queries = [EvaluationQuery("alpha query", frozenset({"a"}))]

    result = evaluate_embeddings(TinyEmbedding(), documents, queries, "document_id")

    assert result["embedding_dimension"] == 2
    assert result["raw_vector_storage_bytes"] == 16
    assert result["labeled_semantic_similarity"]["mean_reciprocal_rank"] == 1.0
    assert result["labeled_semantic_similarity"]["relevance_margin"] > 0


def test_retrieval_metrics_use_labeled_relevance():
    query_rows = [
        EvaluationQuery("first", frozenset({"a"})),
        EvaluationQuery("second", frozenset({"b"})),
    ]
    documents = [
        Document(page_content="a", metadata={"document_id": "a"}),
        Document(page_content="b", metadata={"document_id": "b"}),
    ]
    rankings = {"first": [documents[0], documents[1]], "second": [documents[0], documents[1]]}

    result = evaluate_retrieval(
        query_rows,
        lambda query, top_k: rankings[query][:top_k],
        "document_id",
        [1, 2],
    )

    at_one = result["metrics"]["1"]
    assert at_one["recall@1"] == 0.5
    assert at_one["precision@1"] == 0.5
    assert at_one["mrr@1"] == 0.5
    assert at_one["hit_rate@1"] == 0.5
    assert at_one["relevant_document_coverage@1"] == 0.5
    assert result["metrics"]["2"]["mrr@2"] == 0.75
    assert DeepEval().evaluate_retrieval(
        query_rows,
        lambda query, top_k: rankings[query][:top_k],
        "document_id",
        [1],
    )["metrics"]["1"]["recall@1"] == 0.5


def test_retrieval_metrics_do_not_count_duplicate_chunks_as_new_documents():
    query = EvaluationQuery("alpha?", frozenset({"a"}))
    documents = [
        Document(page_content="first chunk", metadata={"document_id": "a"}),
        Document(page_content="second chunk", metadata={"document_id": "a"}),
    ]

    result = evaluate_retrieval(
        [query],
        lambda _, top_k: documents[:top_k],
        "document_id",
        [2],
    )

    metrics = result["metrics"]["2"]
    assert metrics["recall@2"] == 1.0
    assert metrics["precision@2"] == 0.5
    assert metrics["ndcg@2"] == 1.0


def test_model_reasoning_reports_judged_retrieval_failures():
    query = EvaluationQuery("What is alpha?", frozenset({"alpha"}))
    evaluator = ModelBasedReasoningEvaluator(
        lambda _, __: {
            "relevance": 2,
            "sufficiency": 1,
            "explanation": "The context does not explain the term.",
            "chunk_assessments": [
                {
                    "chunk_id": "noise",
                    "relevance": 1,
                    "redundant": False,
                    "explanation": "Unrelated passage.",
                }
            ],
        }
    )

    result = evaluator.evaluate([(query, [Document(page_content="noise")])])

    assert "not Minimum Bayes Risk" in result["methodology"]
    assert result["mean_sufficiency_1_to_5"] == 1.0
    assert len(result["failure_cases"]) == 2


def test_official_deepeval_metrics_receive_actual_retrieved_context():
    class FakeTestCase:
        def __init__(self, **values):
            self.values = values

    class FakeMetric:
        def __init__(self, **_):
            self.score = 0.75
            self.reason = "Relevant reference evidence was retrieved."

        def measure(self, test_case):
            assert test_case.values["retrieval_context"] == ["actual Qdrant passage"]

    query = EvaluationQuery(
        "What is alpha?",
        frozenset({"alpha"}),
        expected_output="Alpha is the first letter.",
    )
    result = DeepEvalRAGEvaluator(
        model=object(),
        metric_types={"contextual_relevancy": FakeMetric},
        test_case_type=FakeTestCase,
    ).evaluate([(query, [Document(page_content="actual Qdrant passage")])])

    assert result["library"] == "deepeval"
    assert result["mean_scores"]["contextual_relevancy"] == 0.75
    assert DeepEval().evaluate_with_deepeval(
        [(query, [Document(page_content="actual Qdrant passage")])],
        model=object(),
        metric_types={"contextual_relevancy": FakeMetric},
        test_case_type=FakeTestCase,
    )["library"] == "deepeval"


def test_deepeval_openrouter_adapter_supports_structured_responses():
    from pydantic import BaseModel

    class JudgeResult(BaseModel):
        score: int

    class FakeClient:
        def invoke(self, messages):
            assert "Judge this" in messages[0].content
            return SimpleResponse('{"score": 4}')

    model = OpenRouterDeepEvalModel()
    model.client = FakeClient()

    assert model.generate("Judge this") == '{"score": 4}'
    assert model.generate("Judge this", JudgeResult) == JudgeResult(score=4)


def test_official_deepeval_metric_constructors_accept_custom_judge():
    evaluator = DeepEvalRAGEvaluator(model=OpenRouterDeepEvalModel())

    metrics = [
        metric_type(
            model=evaluator.model,
            threshold=None,
            include_reason=True,
            async_mode=False,
        )
        for metric_type in evaluator.metric_types.values()
    ]

    assert len(metrics) == 3
