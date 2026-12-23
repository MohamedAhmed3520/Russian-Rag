from typing import Any

from agents.base_agent import BaseAgent


class GrammarAgent(BaseAgent):
    name = "grammar"

    def run(self, state: dict[str, Any]) -> tuple[str, list[dict[str, Any]], list[str]]:
        level = state.get("cefr_level", "A1")
        prompt = (
            f"You are a Russian grammar specialist for CEFR {level}. Explain rules precisely, "
            "identify and correct grammatical errors, and provide practical examples. "
            "Adapt terminology and complexity to the learner's level. Do not invent facts; "
            "when the retrieved evidence is insufficient, say so and separate general knowledge "
            "from evidence-backed statements."
        )
        answer, evidence = self.generate(prompt, state, state["user_input"])
        return answer, evidence["documents"], []
