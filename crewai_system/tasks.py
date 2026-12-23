from crewai import Agent, Task

from crewai_system.agents import SPECIALISTS


TASK_INSTRUCTIONS = {
    "grammar": (
        "Explain the requested grammar clearly, correct mistakes, and give level-appropriate "
        "examples. Use search_grammar_knowledge or general learning-material search when useful."
    ),
    "vocabulary": (
        "Explain vocabulary in context with translations, natural examples, and relevant "
        "synonyms or antonyms. Use the vocabulary knowledge search tool."
    ),
    "conversation": (
        "Start or continue the requested Russian roleplay at the student's level. Keep context "
        "and give constructive corrections where helpful."
    ),
    "assessment": (
        "Generate or evaluate the requested quiz or exercises. Calculate scores only when answers "
        "are available, identify mistake types, and recommend follow-up practice."
    ),
}


def create_tasks(
    user_input: str,
    cefr_level: str,
    student_profile: dict,
    conversation_context: str,
    selected_specialists: list[str],
    coordinator: Agent,
    specialists: dict[str, Agent],
) -> tuple[Task, list[Task], Task]:
    selected = ", ".join(selected_specialists)
    routing_task = Task(
        description=(
            f"Validate the selected specialist sequence for: {user_input}\n"
            f"CEFR level: {cefr_level}\nSelected specialists: {selected}\n"
            "Use student history when relevant. Confirm the sequence and note ambiguity briefly; "
            "do not add specialists outside the selected list."
        ),
        expected_output="A concise confirmation of specialist coverage and CEFR level.",
        agent=coordinator,
    )
    specialist_tasks = []
    for name in selected_specialists:
        spec = SPECIALISTS[name]
        specialist_tasks.append(
            Task(
                description=(
                    f"{TASK_INSTRUCTIONS[name]}\n"
                    f"Student request: {user_input}\n"
                    f"CEFR level: {cefr_level}\n"
                    f"Persistent learning profile: {student_profile}\n"
                    f"Conversation context:\n{conversation_context or 'No previous messages.'}"
                ),
                expected_output=(
                    f"A complete learner-facing {name} result, grounded in retrieved material "
                    "when it is available."
                ),
                agent=specialists[name],
                context=[routing_task],
                guardrail_max_retries=2,
            )
        )
    review_task = Task(
        description=(
            "Review and combine the coordinator confirmation and all specialist results. "
            "Remove contradictions and duplication, keep the learner's CEFR level in mind, "
            "and preserve source-grounded claims."
        ),
        expected_output="One clear, accurate final answer for the Russian learner.",
        agent=coordinator,
        context=[routing_task, *specialist_tasks],
        guardrail_max_retries=2,
    )
    return routing_task, specialist_tasks, review_task
