import json
from dataclasses import dataclass
from typing import Any

from crewai.tools import tool

from services.rag_service import RAGService
from services.student_memory import StudentMemory


@dataclass(frozen=True)
class CrewTools:
    grammar: Any
    vocabulary: Any
    learning: Any
    history: Any
    save: Any
    retrieved_sources: list[dict[str, Any]]


def _create_rag_tools(
    rag_service: RAGService,
    top_k: int = 5,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    retrieved_sources: list[dict[str, Any]] = []

    def serialize_evidence(query: str, cefr_level: str = "A1") -> str:
        evidence = rag_service.retrieve(
            query,
            top_k=top_k,
            cefr_level=cefr_level,
        )
        documents = evidence["documents"]
        if not documents:
            return json.dumps(
                {"query": query, "sources": [], "context": ""},
                ensure_ascii=False,
            )
        sources = []
        for document in documents:
            metadata = dict(document.metadata or {})
            source = {
                "source": metadata.get("source") or metadata.get("file_name") or "unknown",
                "page": metadata.get("page", metadata.get("page_number")),
                "chunk": metadata.get("chunk_index"),
                "text": document.page_content,
            }
            sources.append(source)
            if source not in retrieved_sources:
                retrieved_sources.append(source)
        return json.dumps(
            {"query": query, "sources": sources, "context": evidence["context"]},
            ensure_ascii=False,
        )

    @tool("search_grammar_knowledge")
    def search_grammar_knowledge(query: str, cefr_level: str = "A1") -> str:
        """Search the existing Qdrant-backed RAG corpus for Russian grammar evidence."""
        return serialize_evidence(f"Russian grammar: {query}", cefr_level)

    @tool("search_vocabulary_knowledge")
    def search_vocabulary_knowledge(query: str, cefr_level: str = "A1") -> str:
        """Search the existing Qdrant-backed RAG corpus for vocabulary and usage evidence."""
        return serialize_evidence(f"Russian vocabulary: {query}", cefr_level)

    @tool("search_russian_learning_materials")
    def search_russian_learning_materials(query: str, cefr_level: str = "A1") -> str:
        """Search the existing Qdrant-backed RAG corpus for general Russian learning evidence."""
        return serialize_evidence(query, cefr_level)

    return {
        "grammar": search_grammar_knowledge,
        "vocabulary": search_vocabulary_knowledge,
        "learning": search_russian_learning_materials,
    }, retrieved_sources


def _create_student_tools(
    memory: StudentMemory,
    student_id: str,
) -> dict[str, Any]:
    @tool("retrieve_student_learning_history")
    def retrieve_student_learning_history() -> str:
        """Retrieve the persistent CEFR level, learning history, mistakes, assessments, and recommendations."""
        profile = memory.get_profile(student_id)
        return json.dumps(profile, ensure_ascii=False)

    @tool("save_learning_progress")
    def save_learning_progress(
        cefr_level: str = "",
        assessment_score: float | None = None,
        mistake_types: str = "",
        recommendations: str = "",
    ) -> str:
        """Persist CEFR progress, an optional assessment score, mistakes, and learning recommendations."""
        if cefr_level:
            memory.update_level(student_id, cefr_level)
        mistakes = [item.strip() for item in mistake_types.split("|") if item.strip()]
        recs = [item.strip() for item in recommendations.split("|") if item.strip()]
        profile = memory.record_assessment(
            student_id,
            score=assessment_score,
            mistake_types=mistakes,
            recommendations=recs,
        )
        return json.dumps(profile, ensure_ascii=False)

    return {
        "history": retrieve_student_learning_history,
        "save": save_learning_progress,
    }


def create_tools(
    rag_service: RAGService,
    memory: StudentMemory,
    student_id: str,
    top_k: int = 5,
) -> CrewTools:
    rag, retrieved_sources = _create_rag_tools(rag_service, top_k)
    student = _create_student_tools(memory, student_id)
    return CrewTools(
        grammar=rag["grammar"],
        vocabulary=rag["vocabulary"],
        learning=rag["learning"],
        history=student["history"],
        save=student["save"],
        retrieved_sources=retrieved_sources,
    )
