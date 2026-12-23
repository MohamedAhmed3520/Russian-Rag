from typing import Any

from rag.generator import Generator
from services.rag_service import RAGService


class BaseAgent:
    name = "base"

    def __init__(
        self,
        rag_service: RAGService,
        generator: Generator | None = None,
        top_k: int = 5,
    ) -> None:
        self.rag_service = rag_service
        self.generator = generator or Generator()
        self.top_k = top_k

    def run(self, state: dict[str, Any]) -> tuple[str, list[dict[str, Any]], list[str]]:
        raise NotImplementedError

    def generate(self, system_prompt: str, state: dict[str, Any], query: str) -> tuple[str, dict[str, Any]]:
        evidence = self.rag_service.retrieve(
            query,
            top_k=self.top_k,
            cefr_level=state.get("cefr_level", "A1"),
        )
        request = (
            f"CEFR level: {state.get('cefr_level', 'A1')}\n"
            f"Conversation context:\n{_format_context(state)}\n\n"
            f"User request:\n{query}\n\n"
            f"Retrieved evidence:\n{evidence['context'] or 'No relevant passages retrieved.'}"
        )
        answer = self.generator.generate(request, evidence["context"], system_prompt)
        return answer, evidence


def _format_context(state: dict[str, Any]) -> str:
    outputs = state.get("agent_outputs", {})
    history = state.get("conversation_history", [])
    parts = [
        f"{entry.get('role', 'user')}: {entry.get('content', '')}"
        for entry in history[-12:]
    ]
    parts.extend(f"{name}: {text}" for name, text in outputs.items())
    return "\n".join(parts) if parts else "No previous conversation context."
