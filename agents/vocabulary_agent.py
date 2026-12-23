from typing import Any

from agents.base_agent import BaseAgent


class VocabularyAgent(BaseAgent):
    name = "vocabulary"

    def run(self, state: dict[str, Any]) -> tuple[str, list[dict[str, Any]], list[str]]:
        level = state.get("cefr_level", "A1")
        prompt = (
            f"You are a Russian vocabulary specialist for CEFR {level}. Explain contextual meanings, "
            "translations, synonyms, antonyms, collocations, and example sentences with English "
            "translations. Include short exercises when useful. Do not invent translations."
        )
        answer, evidence = self.generate(prompt, state, state["user_input"])
        return answer, evidence["documents"], []
