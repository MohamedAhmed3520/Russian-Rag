from crewai import Agent, LLM

from crewai_system.config import CrewSettings
from crewai_system.tools import CrewTools


SPECIALISTS = {
    "grammar": {
        "role": "Expert Russian Grammar Teacher",
        "goal": "Explain Russian grammar accurately at the student's CEFR level.",
        "backstory": (
            "A patient Russian linguistics teacher who explains cases, aspect, conjugation, "
            "and corrections with evidence-based examples."
        ),
        "tool_names": ("grammar", "learning", "history", "save"),
    },
    "vocabulary": {
        "role": "Russian Vocabulary Specialist",
        "goal": "Explain practical Russian vocabulary in context.",
        "backstory": (
            "An experienced lexicology tutor focused on contextual meanings, natural usage, "
            "translations, synonyms, and memorable examples."
        ),
        "tool_names": ("vocabulary", "learning", "history", "save"),
    },
    "conversation": {
        "role": "Russian Conversation Coach",
        "goal": "Help the student communicate naturally in Russian.",
        "backstory": (
            "A supportive speaking coach who sustains realistic roleplay, adapts complexity, "
            "and corrects mistakes constructively."
        ),
        "tool_names": ("learning", "history", "save"),
    },
    "assessment": {
        "role": "Russian Language Assessment Specialist",
        "goal": "Evaluate learning and recommend targeted practice.",
        "backstory": (
            "A fair language assessor who creates exercises, evaluates submitted answers, "
            "tracks recurring errors, and suggests concrete next steps."
        ),
        "tool_names": ("learning", "history", "save"),
    },
}


def create_agents(
    selected_specialists: list[str],
    llm: LLM,
    settings: CrewSettings,
    tools: CrewTools,
) -> tuple[Agent, dict[str, Agent]]:
    coordinator = Agent(
        role="Russian Language Learning Coordinator",
        goal="Coordinate specialist work and validate the final response.",
        backstory=(
            "A Russian curriculum coordinator who understands learner goals and CEFR levels, "
            "checks specialist coverage, and reviews the final response for accuracy and clarity."
        ),
        llm=llm,
        tools=[tools.history],
        allow_delegation=False,
        max_execution_time=settings.timeout_seconds,
        max_iter=4,
        verbose=False,
    )
    specialists: dict[str, Agent] = {}
    for name in selected_specialists:
        spec = SPECIALISTS[name]
        specialists[name] = Agent(
            role=spec["role"],
            goal=spec["goal"],
            backstory=spec["backstory"],
            llm=llm,
            tools=[getattr(tools, tool_name) for tool_name in spec["tool_names"]],
            allow_delegation=False,
            max_execution_time=settings.timeout_seconds,
            max_iter=6,
            verbose=False,
        )
    return coordinator, specialists
