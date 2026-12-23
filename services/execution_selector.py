from collections.abc import Callable
from typing import Any


LANGGRAPH_ENGINE = "LangGraph Workflows"
CREWAI_ENGINE = "CrewAI Multi-Agent System"
AVAILABLE_ENGINES = (LANGGRAPH_ENGINE, CREWAI_ENGINE)


def execute_selected_engine(
    engine: str,
    user_input: str,
    cefr_level: str,
    top_k: int,
    conversation_history: list[dict[str, str]],
    langgraph_service_factory: Callable[[], Any],
    crewai_service_factory: Callable[[], Any],
) -> dict[str, Any]:
    if engine == LANGGRAPH_ENGINE:
        service = langgraph_service_factory()
    elif engine == CREWAI_ENGINE:
        service = crewai_service_factory()
    else:
        raise ValueError(f"Unknown execution engine: {engine}")
    return service.invoke(
        user_input,
        cefr_level=cefr_level,
        top_k=top_k,
        conversation_history=conversation_history,
    )
