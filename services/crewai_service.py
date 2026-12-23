import logging
from typing import Any

from crewai import Agent, Task

from crewai_system.agents import create_agents
from crewai_system.config import get_crew_settings
from crewai_system.crews import create_crew
from crewai_system.tasks import create_tasks
from crewai_system.tools import CrewTools, create_tools
from services.student_memory import StudentMemory
from utils.intent import classify_intent


logger = logging.getLogger("lingo.crewai")


class CrewAIService:
    def __init__(
        self,
        rag_service: Any,
        student_memory: StudentMemory,
        student_id: str,
        top_k: int = 5,
        llm: Any | None = None,
    ) -> None:
        self.rag_service = rag_service
        self.student_memory = student_memory
        self.student_id = student_id
        self.top_k = top_k
        self.settings = get_crew_settings()
        self.llm = llm or self.settings.create_llm()
        self.last_agents: list[Agent] = []
        self.last_tasks: list[Task] = []
        self.last_crew = None
        self.last_tools: CrewTools | None = None

    def invoke(
        self,
        user_input: str,
        cefr_level: str = "A1",
        top_k: int | None = None,
        conversation_history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        if top_k is not None:
            self.top_k = top_k
        selected_specialists = classify_intent(user_input)
        profile = self.student_memory.update_level(self.student_id, cefr_level)
        tools = create_tools(
            self.rag_service,
            self.student_memory,
            self.student_id,
            top_k=self.top_k,
        )
        coordinator, specialists = create_agents(
            selected_specialists,
            llm=self.llm,
            settings=self.settings,
            tools=tools,
        )
        context = "\n".join(
            f"{entry.get('role', 'user')}: {entry.get('content', '')}"
            for entry in (conversation_history or [])[-12:]
        )
        routing_task, specialist_tasks, review_task = create_tasks(
            user_input=user_input,
            cefr_level=cefr_level,
            student_profile=profile,
            conversation_context=context,
            selected_specialists=selected_specialists,
            coordinator=coordinator,
            specialists=specialists,
        )
        agents = [coordinator, *specialists.values()]
        tasks = [routing_task, *specialist_tasks, review_task]
        crew = create_crew(agents, tasks)
        self.last_agents = agents
        self.last_tasks = tasks
        self.last_crew = crew
        self.last_tools = tools

        try:
            result = crew.kickoff()
        except TimeoutError as exc:
            logger.exception("CrewAI timed out")
            raise RuntimeError("CrewAI execution timed out. Please try again.") from exc
        except Exception as exc:
            logger.exception("CrewAI execution failed")
            raise RuntimeError(
                f"CrewAI execution failed ({type(exc).__name__}). Please try again."
            ) from exc

        task_outputs = getattr(result, "tasks_output", None) or []
        specialist_outputs: dict[str, str] = {}
        for index, name in enumerate(selected_specialists, start=1):
            if index < len(task_outputs):
                output = task_outputs[index]
                specialist_outputs[name] = str(getattr(output, "raw", output)).strip()

        sources = [
            {
                "page_content": str(source["text"]),
                "metadata": {
                    "source": source["source"],
                    "page": source["page"],
                    "chunk_index": source["chunk"],
                },
            }
            for source in tools.retrieved_sources
        ]
        logger.info(
            "CrewAI complete specialists=%s task_count=%d",
            ",".join(selected_specialists),
            len(task_outputs),
        )
        return {
            "engine": "CrewAI Multi-Agent System",
            "route": selected_specialists,
            "agent_outputs": specialist_outputs,
            "final_answer": str(getattr(result, "raw", result)).strip(),
            "sources": sources,
            "errors": [],
        }
