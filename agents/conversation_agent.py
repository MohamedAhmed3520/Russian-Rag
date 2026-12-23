from typing import Any

from agents.base_agent import BaseAgent


class ConversationAgent(BaseAgent):
    name = "conversation"

    def run(self, state: dict[str, Any]) -> tuple[str, list[dict[str, Any]], list[str]]:
        level = state.get("cefr_level", "A1")
        prompt = (
            f"You are a Russian conversation coach for CEFR {level}. Simulate a natural roleplay, "
            "ask one or two follow-up questions, maintain context, and correct mistakes constructively "
            "with a brief explanation and a more natural alternative."
        )
        answer, evidence = self.generate(prompt, state, state["user_input"])
        return answer, evidence["documents"], []
