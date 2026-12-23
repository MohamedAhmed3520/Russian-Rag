from crewai import Agent, Crew, LLM, Task

from crewai_system.config import CrewSettings
from graph import workflow as langgraph_workflow_module
from services.execution_selector import (
    CREWAI_ENGINE,
    LANGGRAPH_ENGINE,
    execute_selected_engine,
)
from services.crewai_service import CrewAIService
from services.langgraph_service import LangGraphService
from services.student_memory import StudentMemory
from utils.intent import classify_intent


class MockRAGService:
    def retrieve(self, query, top_k=5, cefr_level="A1", metadata_filter=None):
        return {
            "documents": [],
            "citations": [],
            "context": "Evidence: the genitive answers whom or what.",
            "cefr_level": cefr_level,
        }


class MockGenerator:
    def generate(self, query, context, system_prompt):
        return "Mock LangGraph answer"


def test_intent_routes_grammar_and_assessment():
    route = classify_intent("Explain the Russian Genitive case and generate five exercises.")
    assert route == ["grammar", "assessment"]


def test_real_crewai_components_are_constructed():
    agent = Agent(
        role="Russian Grammar Teacher",
        goal="Teach grammar",
        backstory="An experienced Russian tutor.",
    )
    task = Task(
        description="Explain the Russian genitive.",
        expected_output="A CEFR-appropriate explanation.",
        agent=agent,
    )
    crew = Crew(agents=[agent], tasks=[task])
    assert isinstance(agent, Agent)
    assert isinstance(task, Task)
    assert isinstance(crew, Crew)


def test_langgraph_executes_without_crewai(monkeypatch):
    monkeypatch.setattr(
        Crew,
        "kickoff",
        lambda self: (_ for _ in ()).throw(AssertionError("CrewAI must not execute")),
    )
    service = LangGraphService(
        MockRAGService(),
        generator=MockGenerator(),
    )
    result = service.invoke("Explain the genitive case.", cefr_level="B1")
    assert result["route"] == ["grammar"]
    assert result["final_answer"] == "Mock LangGraph answer"


def test_crewai_executes_independently_of_langgraph(monkeypatch, tmp_path):
    settings = CrewSettings(
        provider="openrouter",
        model="provider/test:free",
        api_key="test-key",
        base_url="https://openrouter.ai/api/v1",
        timeout_seconds=30,
    )
    monkeypatch.setattr(
        "services.crewai_service.get_crew_settings",
        lambda: settings,
    )
    monkeypatch.setattr(
        langgraph_workflow_module.LangGraphWorkflow,
        "invoke",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("LangGraph must not execute")
        ),
    )

    class KickoffResult:
        raw = "Combined CrewAI answer"
        tasks_output = []

    monkeypatch.setattr(Crew, "kickoff", lambda self: KickoffResult())
    service = CrewAIService(
        MockRAGService(),
        student_memory=StudentMemory(tmp_path / "student.db"),
        student_id="test-student",
        llm=LLM(model="openrouter/provider/test:free", api_key="test-key"),
    )
    result = service.invoke(
        "Explain the genitive and generate five exercises.",
        cefr_level="B1",
    )

    assert isinstance(service.last_crew, Crew)
    assert all(isinstance(agent, Agent) for agent in service.last_agents)
    assert all(isinstance(task, Task) for task in service.last_tasks)
    assert service.last_crew.process.value == "sequential"
    assert result["route"] == ["grammar", "assessment"]
    assert result["final_answer"] == "Combined CrewAI answer"


def test_crewai_rag_tool_uses_shared_retriever(tmp_path):
    from crewai_system.tools import create_tools

    tools = create_tools(
        MockRAGService(),
        StudentMemory(tmp_path / "student.db"),
        "test-student",
        top_k=3,
    )
    result = tools.grammar.run(query="genitive", cefr_level="B1")
    assert "genitive" in result


def test_selector_initializes_only_the_selected_engine():
    calls = []

    class Service:
        def __init__(self, engine):
            self.engine = engine

        def invoke(self, user_input, **kwargs):
            calls.append(self.engine)
            return {"engine": self.engine}

    result = execute_selected_engine(
        engine=LANGGRAPH_ENGINE,
        user_input="Explain the genitive.",
        cefr_level="A1",
        top_k=5,
        conversation_history=[],
        langgraph_service_factory=lambda: Service("langgraph"),
        crewai_service_factory=lambda: Service("crewai"),
    )
    assert result == {"engine": "langgraph"}
    assert calls == ["langgraph"]

    result = execute_selected_engine(
        engine=CREWAI_ENGINE,
        user_input="Explain the genitive.",
        cefr_level="A1",
        top_k=5,
        conversation_history=[],
        langgraph_service_factory=lambda: Service("langgraph"),
        crewai_service_factory=lambda: Service("crewai"),
    )
    assert result == {"engine": "crewai"}
    assert calls == ["langgraph", "crewai"]
