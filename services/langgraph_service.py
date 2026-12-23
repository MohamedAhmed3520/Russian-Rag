from typing import Any

from graph.workflow import LangGraphWorkflow


class LangGraphService:
    def __init__(
        self,
        rag_service: Any,
        generator: Any | None = None,
        top_k: int = 5,
    ) -> None:
        self.workflow = LangGraphWorkflow(
            rag_service,
            generator=generator,
            top_k=top_k,
        )

    def invoke(
        self,
        user_input: str,
        cefr_level: str = "A1",
        top_k: int = 5,
        conversation_history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        return self.workflow.invoke(
            user_input,
            cefr_level=cefr_level,
            top_k=top_k,
            conversation_history=conversation_history,
        )
