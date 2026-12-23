import re
from typing import Any

from agents.base_agent import BaseAgent


class AssessmentAgent(BaseAgent):
    name = "assessment"

    def run(self, state: dict[str, Any]) -> tuple[str, list[dict[str, Any]], list[str]]:
        level = state.get("cefr_level", "A1")
        prompt = (
            f"You are a Russian assessment specialist for CEFR {level}. Generate clear questions or "
            "exercises, provide an answer key, evaluate any answer included in the request, and "
            "recommend one or two targeted follow-up exercises. Avoid claiming automatic scoring "
            "unless a score is explicitly calculated."
        )
        answer, evidence = self.generate(prompt, state, state["user_input"])
        return answer, evidence["documents"], []
