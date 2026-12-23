from typing import Any, Literal, TypedDict


AgentName = Literal["grammar", "vocabulary", "conversation", "assessment"]


class AgentState(TypedDict, total=False):
    user_input: str
    cefr_level: str
    conversation_history: list[dict[str, str]]
    route: list[AgentName]
    route_index: int
    agent_outputs: dict[str, str]
    sources: list[dict[str, Any]]
    final_answer: str
    errors: list[str]
    execution_count: int
