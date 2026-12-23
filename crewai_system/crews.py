from crewai import Agent, Crew, Process, Task


def create_crew(
    agents: list[Agent],
    tasks: list[Task],
    max_rpm: int | None = None,
) -> Crew:
    return Crew(
        agents=agents,
        tasks=tasks,
        process=Process.sequential,
        verbose=False,
        max_rpm=max_rpm,
    )
