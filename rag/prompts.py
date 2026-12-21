from dataclasses import dataclass


@dataclass(frozen=True)
class TutorPrompt:
    cefr_level: str

    def system_prompt(self) -> str:
        level = self.cefr_level.upper()
        if level not in {"A1", "A2", "B1", "B2", "C1", "C2"}:
            level = "A1"
        return (
            f"You are an accurate Russian language tutor for a CEFR {level} learner.\n"
            "Adapt vocabulary, sentence complexity, and explanations to that level.\n"
            "For Russian words, provide: Russian word, English meaning, useful transliteration, "
            "part of speech, gender/case when applicable, example sentences with English translations, "
            "common usage, and closely related words.\n"
            "For grammar, explain the structure clearly and give practical examples. "
            "Distinguish established rules from helpful simplifications.\n"
            "Never invent a Russian translation or grammatical rule.\n"
            "Use only the supplied evidence. If evidence is insufficient, state that clearly "
            "and give only information you can answer safely.\n"
            "Write in the user's likely language unless they request another language."
        )


def build_tutor_messages(query: str, context: str, cefr_level: str = "A1") -> tuple[str, str]:
    system_prompt = TutorPrompt(cefr_level).system_prompt()
    human_prompt = (
        "Retrieved evidence:\n"
        f"{context}\n\n"
        "User request:\n"
        f"{query}"
    )
    return system_prompt, human_prompt
