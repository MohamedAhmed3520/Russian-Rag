from typing import Any

from langgraph.graph import END, START, StateGraph

from agents.assessment_agent import AssessmentAgent
from agents.conversation_agent import ConversationAgent
from agents.grammar_agent import GrammarAgent
from agents.orchestrator import classify_intent
from agents.vocabulary_agent import VocabularyAgent
from graph.routing import route_next
from graph.state import AgentState


class LangGraphWorkflow:
    def __init__(self, rag_service: Any, generator: Any | None = None, top_k: int = 5) -> None:
        self.agents = {
            "grammar": GrammarAgent(rag_service, generator=generator, top_k=top_k),
            "vocabulary": VocabularyAgent(rag_service, generator=generator, top_k=top_k),
            "conversation": ConversationAgent(rag_service, generator=generator, top_k=top_k),
            "assessment": AssessmentAgent(rag_service, generator=generator, top_k=top_k),
        }
        self.graph = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(AgentState)
        graph.add_node("orchestrator", self._orchestrator)
        graph.add_node("grammar", self._run_grammar)
        graph.add_node("vocabulary", self._run_vocabulary)
        graph.add_node("conversation", self._run_conversation)
        graph.add_node("assessment", self._run_assessment)
        graph.add_node("validate", self._validate)

        graph.add_edge(START, "orchestrator")
        graph.add_conditional_edges(
            "orchestrator",
            route_next,
            {
                "grammar": "grammar",
                "vocabulary": "vocabulary",
                "conversation": "conversation",
                "assessment": "assessment",
                "validate": "validate",
            },
        )
        for name in ("grammar", "vocabulary", "conversation", "assessment"):
            graph.add_conditional_edges(
                name,
                route_next,
                {
                    "grammar": "grammar",
                    "vocabulary": "vocabulary",
                    "conversation": "conversation",
                    "assessment": "assessment",
                    "validate": "validate",
                },
            )
        graph.add_edge("validate", END)
        return graph.compile()

    @staticmethod
    def _orchestrator(state: AgentState) -> dict[str, Any]:
        return {
            "route": classify_intent(state["user_input"]),
            "route_index": 0,
            "agent_outputs": {},
            "sources": [],
            "errors": [],
            "execution_count": 0,
        }

    def _run_agent(self, name: str, state: AgentState) -> dict[str, Any]:
        if int(state.get("execution_count", 0)) >= 4:
            return {
                "errors": list(state.get("errors", [])) + ["Execution limit reached."],
                "route_index": len(state.get("route", [])),
            }
        try:
            answer, documents, errors = self.agents[name].run(state)
        except Exception as exc:
            answer = ""
            documents = []
            errors = [f"{name.capitalize()} agent failed: {type(exc).__name__}"]

        outputs = dict(state.get("agent_outputs", {}))
        if answer:
            outputs[name] = answer
        sources = list(state.get("sources", []))
        for document in documents:
            source = {
                "page_content": str(getattr(document, "page_content", "")),
                "metadata": dict(getattr(document, "metadata", {}) or {}),
            }
            if source not in sources:
                sources.append(source)
        return {
            "agent_outputs": outputs,
            "sources": sources,
            "errors": list(state.get("errors", [])) + errors,
            "execution_count": int(state.get("execution_count", 0)) + 1,
            "route_index": int(state.get("route_index", 0)) + 1,
        }

    def _run_grammar(self, state: AgentState) -> dict[str, Any]:
        return self._run_agent("grammar", state)

    def _run_vocabulary(self, state: AgentState) -> dict[str, Any]:
        return self._run_agent("vocabulary", state)

    def _run_conversation(self, state: AgentState) -> dict[str, Any]:
        return self._run_agent("conversation", state)

    def _run_assessment(self, state: AgentState) -> dict[str, Any]:
        return self._run_agent("assessment", state)

    @staticmethod
    def _validate(state: AgentState) -> dict[str, Any]:
        outputs = state.get("agent_outputs", {})
        if not outputs:
            return {
                "final_answer": (
                    "I could not generate a reliable answer. "
                    "Please check the AI provider and try again."
                ),
                "errors": list(state.get("errors", [])) + ["No agent produced a response."],
            }
        if len(outputs) == 1:
            final_answer = next(iter(outputs.values()))
        else:
            final_answer = "\n\n".join(
                f"{name.capitalize()}:\n{text}" for name, text in outputs.items()
            )
        return {"final_answer": final_answer}

    def invoke(
        self,
        user_input: str,
        cefr_level: str = "A1",
        top_k: int = 5,
        conversation_history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        for agent in self.agents.values():
            agent.top_k = top_k
        return self.graph.invoke(
            {
                "user_input": user_input,
                "cefr_level": cefr_level,
                "conversation_history": conversation_history or [],
                "route": [],
                "route_index": 0,
                "agent_outputs": {},
                "sources": [],
                "errors": [],
                "execution_count": 0,
            }
        )


LingoWorkflow = LangGraphWorkflow
