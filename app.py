from __future__ import annotations

import hashlib
import html
import os
import tempfile
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

import streamlit as st

from config import get_settings
from rag.generator import OpenRouterConfigurationError, OpenRouterRequestError
from rag.loader import Loader
from services.rag_service import RAGService
from services.student_memory import StudentMemory
from services.execution_selector import (
    AVAILABLE_ENGINES,
    CREWAI_ENGINE,
    LANGGRAPH_ENGINE,
    execute_selected_engine,
)
from services.whisper_service import WhisperFineService, WhisperValidationError

if TYPE_CHECKING:
    from rag.pipeline import RAGPipeline


st.set_page_config(
    page_title="Lingo · Russian Learning AI",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

CEFR_LEVELS = ["A1", "A2", "B1", "B2", "C1", "C2"]
SUPPORTED_UPLOADS = ["txt", "md", "markdown", "csv", "json", "pdf", "html", "htm", "docx"]
SUGGESTED_QUESTIONS = [
    "Когда использовать винительный падеж?",
    "В чём разница между знать и уметь?",
    "Как образовать прошедшее время?",
    "Объясни разницу между идти и ходить",
]


def _init_state() -> None:
    defaults = {
        "chat_history": [],
        "rag_pipeline": None,
        "langgraph_service": None,
        "crewai_service": None,
        "student_memory": None,
        "student_id": str(uuid.uuid4()),
        "pending_documents": [],
        "uploaded_digests": set(),
        "uploaded_names": [],
        "cefr_level": "A1",
        "top_k": 5,
        "execution_engine": "LangGraph Workflows",
        "pending_audio_text": None,
        "audio_transcript": None,
        "whisper_file_name": None,
        "assessment_profile": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _escape(value: Any) -> str:
    return html.escape(str(value if value is not None else ""), quote=True)


def _render_message(
    role: str,
    content: str,
    agents: list[str] | None = None,
    engine: str | None = None,
) -> None:
    is_user = role == "user"
    label = "YOU" if is_user else "AI"
    row_class = "message-row user-row" if is_user else "message-row assistant-row"
    avatar_class = "avatar user-avatar" if is_user else "avatar assistant-avatar"
    bubble_class = "bubble user-bubble" if is_user else "bubble assistant-bubble"
    st.markdown(
        f"""
        <div class="{row_class}">
            <div class="{avatar_class}">{label}</div>
            <div class="{bubble_class}">{_escape(content)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if engine:
        caption = engine
        if agents:
            caption += " · " + " → ".join(agents)
        st.caption(caption)


def _render_sources(citations: list[dict[str, Any]], sources: list[dict[str, Any]]) -> None:
    if not citations and not sources:
        st.caption("No source passages were returned for this answer.")
        return

    count = len(sources) or len(citations)
    with st.expander(f"Sources & retrieved passages · {count}", expanded=False):
        if sources:
            for index, source in enumerate(sources, start=1):
                metadata = source.get("metadata") or {}
                name = metadata.get("file_name") or metadata.get("source") or "Unknown source"
                page = metadata.get("page", metadata.get("page_number"))
                chunk = metadata.get("chunk_index")
                details = []
                if page is not None:
                    details.append(f"Page {page}")
                if chunk is not None:
                    details.append(f"Chunk {int(chunk) + 1}")
                detail_text = " · ".join(details)
                st.markdown(
                    f"""
                    <div class="source-card">
                        <div class="source-heading">
                            <span class="source-number">[{index}]</span>
                            <span class="source-name">{_escape(name)}</span>
                            <span class="source-detail">{_escape(detail_text)}</span>
                        </div>
                        <div class="source-snippet">{_escape(source.get("page_content", ""))}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            for index, citation in enumerate(citations, start=1):
                page = citation.get("page")
                page_text = f" · Page {page}" if page is not None else ""
                st.markdown(
                    f"""
                    <div class="source-card">
                        <div class="source-heading">
                            <span class="source-number">[{index}]</span>
                            <span class="source-name">{_escape(citation.get("source", "Unknown source"))}</span>
                            <span class="source-detail">{_escape(page_text)}</span>
                        </div>
                        <div class="source-snippet">{_escape(citation.get("snippet", ""))}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def _serialize_result(result: dict[str, Any]) -> dict[str, Any]:
    sources = []
    for document in result.get("documents", []):
        sources.append(
            {
                "page_content": str(getattr(document, "page_content", "")),
                "metadata": dict(getattr(document, "metadata", {}) or {}),
            }
        )

    citations = []
    for citation in result.get("citations", []):
        citations.append(
            {
                "source": str(getattr(citation, "source", "Unknown source")),
                "page": getattr(citation, "page", None),
                "snippet": str(getattr(citation, "snippet", "")),
            }
        )

    return {
        "answer": str(result.get("answer", "")),
        "sources": sources,
        "citations": citations,
    }


def _get_pipeline() -> RAGPipeline:
    from rag.pipeline import RAGPipeline

    pipeline = st.session_state.rag_pipeline
    if pipeline is None:
        pipeline = RAGPipeline()
        st.session_state.rag_pipeline = pipeline

    pending_documents = st.session_state.pending_documents
    if pending_documents:
        pipeline.add_documents(pending_documents)
        st.session_state.pending_documents = []
    return pipeline


@st.cache_resource(show_spinner=False)
def _get_whisper_service(
    base_model: str,
    adapter: str,
    device: str,
    max_upload_mb: int,
) -> WhisperFineService:
    return WhisperFineService(
        base_model=base_model,
        adapter=adapter,
        device=device,
        max_upload_mb=max_upload_mb,
    )


def _get_langgraph_service() -> Any:
    service = st.session_state.langgraph_service
    if service is None:
        from services.langgraph_service import LangGraphService

        service = LangGraphService(
            RAGService(_get_pipeline()),
            top_k=st.session_state.top_k,
        )
        st.session_state.langgraph_service = service
    return service


def _get_crewai_service() -> Any:
    service = st.session_state.crewai_service
    if service is None:
        from services.crewai_service import CrewAIService

        service = CrewAIService(
            RAGService(_get_pipeline()),
            student_memory=_get_student_memory(),
            student_id=st.session_state.student_id,
            top_k=st.session_state.top_k,
        )
        st.session_state.crewai_service = service
    return service


def _get_student_memory() -> StudentMemory:
    memory = st.session_state.student_memory
    if memory is None:
        memory = StudentMemory()
        st.session_state.student_memory = memory
    return memory


def _load_uploaded_file(upload: Any) -> list[Any]:
    suffix = Path(upload.name).suffix.lower()
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix="lingo_upload_",
            suffix=suffix,
            delete=False,
        ) as temp_file:
            temp_file.write(upload.getvalue())
            temp_path = temp_file.name

        documents = Loader(temp_path).load()
    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)

    for document in documents:
        metadata = dict(document.metadata or {})
        metadata["source"] = upload.name
        metadata["file_name"] = upload.name
        document.metadata = metadata
    return documents


def _answer_question(question: str, settings: Any) -> None:
    question = question.strip()
    if not question:
        return

    st.session_state.chat_history.append({"role": "user", "content": question})
    _render_message("user", question)

    engine = st.session_state.execution_engine
    if engine == LANGGRAPH_ENGINE and not settings.openrouter_api_key.strip():
        st.error(
            "OpenRouter is not configured. Add OPENROUTER_API_KEY to "
            ".streamlit/secrets.toml or Streamlit Community Cloud secrets, then reload the app."
        )
        return

    try:
        engine_name = engine
        with st.status(f"{engine}: routing your request…", expanded=False) as status:
            result = execute_selected_engine(
                engine=engine,
                user_input=question,
                cefr_level=st.session_state.cefr_level,
                top_k=st.session_state.top_k,
                conversation_history=st.session_state.chat_history[:-1][-12:],
                langgraph_service_factory=_get_langgraph_service,
                crewai_service_factory=_get_crewai_service,
            )
            status.update(
                label=f"{engine}: execution complete",
                state="complete",
            )
        route = list(result.get("route", []))
        agent_labels = {
            "grammar": "Grammar",
            "vocabulary": "Vocabulary",
            "conversation": "Conversation",
            "assessment": "Assessment",
        }
        agent_names = [agent_labels.get(name, name) for name in route]
        message = {
            "answer": str(result.get("final_answer", "")),
            "sources": result.get("sources", []),
            "citations": [],
        }
        st.session_state.chat_history.append(
            {
                "role": "assistant",
                "content": message["answer"],
                "sources": message["sources"],
                "citations": message["citations"],
                "agents": agent_names,
                "engine": engine_name,
            }
        )
        memory = _get_student_memory()
        profile = memory.record_interaction(
            st.session_state.student_id,
            route,
            question,
            message["answer"],
        )
        st.session_state.assessment_profile = profile
        st.rerun()
    except (OpenRouterConfigurationError, OpenRouterRequestError) as exc:
        st.error(str(exc))
    except RuntimeError as exc:
        st.error(str(exc))
    except ModuleNotFoundError as exc:
        missing_module = exc.name or "a required module"
        st.error(f"The RAG backend is missing {missing_module}. Install the project requirements and restart.")
    except Exception:
        st.error("Unable to generate an answer right now. Check the retrieval configuration and try again.")


_init_state()
settings = get_settings()

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        color-scheme: dark;
        --page: #080b14;
        --panel: #101523;
        --panel-soft: #141a2a;
        --line: rgba(167, 180, 218, .12);
        --muted: #929cb3;
        --text: #eef1fa;
        --purple: #9474ff;
        --blue: #5da8ff;
        --field-bg: #111827;
        --field-text: #f0f3fb;
        --field-placeholder: #a7b2c9;
        --field-border: rgba(157, 164, 211, .34);
        --field-focus: #a890ff;
    }
    html, body, .stApp, button, input, textarea, select {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background:
            radial-gradient(ellipse at 68% -12%, rgba(84, 76, 182, .16), transparent 38%),
            radial-gradient(ellipse at 0% 60%, rgba(28, 91, 147, .09), transparent 34%),
            var(--page);
        color: var(--text);
    }
    [data-testid="stHeader"] {
        background: rgba(8, 11, 20, .72);
        backdrop-filter: blur(14px);
    }
    [data-testid="stToolbar"], #MainMenu, footer { visibility: hidden; }
    .block-container {
        max-width: 1160px;
        padding-top: 2rem;
        padding-bottom: 5rem;
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d1220 0%, #0a0e18 100%);
        border-right: 1px solid var(--line);
    }
    section[data-testid="stSidebar"] > div {
        padding-top: 1.4rem;
    }
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #b6bfd2;
    }
    .brand-lockup {
        display: flex;
        align-items: center;
        gap: 12px;
        margin: 0 0 1.65rem;
    }
    .brand-mark {
        width: 42px;
        height: 42px;
        display: grid;
        place-items: center;
        border: 1px solid rgba(163, 143, 255, .36);
        border-radius: 14px;
        background: linear-gradient(145deg, rgba(132, 103, 255, .28), rgba(61, 156, 255, .12));
        color: #c9bcff;
        font-size: 22px;
        box-shadow: 0 8px 24px rgba(89, 73, 195, .18);
    }
    .brand-name {
        color: #f4f3ff;
        font: 800 17px 'Manrope', sans-serif;
        letter-spacing: -.5px;
    }
    .brand-caption, .eyebrow {
        color: #8d99b3;
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 1.8px;
        text-transform: uppercase;
    }
    .sidebar-heading {
        margin: 1.5rem 0 .45rem;
        color: #818da7;
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 1.5px;
        text-transform: uppercase;
    }
    .sidebar-card {
        padding: 13px 14px;
        border: 1px solid var(--line);
        border-radius: 14px;
        background: rgba(255,255,255,.025);
        color: #aab4ca;
        font-size: 12px;
        line-height: 1.55;
    }
    .status-line {
        display: flex;
        align-items: center;
        gap: 8px;
        margin: 8px 0;
        color: #c5ccdc;
        font-size: 12px;
    }
    .status-dot {
        width: 7px;
        height: 7px;
        flex: 0 0 auto;
        border-radius: 50%;
        background: #49d6a0;
        box-shadow: 0 0 12px rgba(73,214,160,.55);
    }
    .status-dot.offline {
        background: #f0ad5a;
        box-shadow: 0 0 12px rgba(240,173,90,.35);
    }
    .hero {
        position: relative;
        overflow: hidden;
        margin: 0 0 1.5rem;
        padding: clamp(25px, 4vw, 42px);
        border: 1px solid rgba(164, 157, 255, .16);
        border-radius: 25px;
        background:
            radial-gradient(ellipse at 85% 20%, rgba(91, 121, 255, .22), transparent 38%),
            linear-gradient(115deg, rgba(30, 30, 62, .94), rgba(15, 25, 45, .92) 58%, rgba(15, 27, 44, .9));
        box-shadow: 0 22px 65px rgba(0,0,0,.22), inset 0 1px rgba(255,255,255,.04);
        animation: rise-in .55s ease-out both;
    }
    .hero:after {
        position: absolute;
        top: -90px;
        right: 4%;
        width: 250px;
        height: 250px;
        border: 1px solid rgba(170, 158, 255, .10);
        border-radius: 50%;
        box-shadow: 0 0 0 28px rgba(170,158,255,.025), 0 0 0 58px rgba(170,158,255,.018);
        content: "";
        pointer-events: none;
    }
    .hero-kicker {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        margin-bottom: 15px;
        color: #c8bbff;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 1.4px;
        text-transform: uppercase;
    }
    .hero-kicker span {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #a890ff;
        box-shadow: 0 0 14px #9274ff;
    }
    .hero h1 {
        position: relative;
        z-index: 1;
        margin: 0;
        color: #f4f5ff;
        font: 800 clamp(30px, 5vw, 48px)/1.12 'Manrope', sans-serif;
        letter-spacing: -1.8px;
    }
    .hero h1 em {
        color: #ad9aff;
        font-style: normal;
    }
    .hero-copy {
        position: relative;
        z-index: 1;
        max-width: 630px;
        margin: 15px 0 0;
        color: #aeb8d0;
        font-size: 15px;
        line-height: 1.7;
    }
    .hero-tags {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 22px;
    }
    .hero-tag {
        padding: 6px 10px;
        border: 1px solid rgba(187, 190, 245, .14);
        border-radius: 999px;
        background: rgba(255,255,255,.045);
        color: #c8cce0;
        font-size: 11px;
    }
    .section-topline {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 12px;
        margin: 1.6rem 0 .8rem;
    }
    .section-title {
        color: #e7eaf5;
        font: 700 15px 'Manrope', sans-serif;
    }
    .section-hint {
        color: #7f8aa2;
        font-size: 11px;
    }
    .welcome-card {
        margin: 1.25rem 0 1rem;
        padding: 22px;
        border: 1px solid var(--line);
        border-radius: 18px;
        background: linear-gradient(135deg, rgba(22,28,44,.84), rgba(13,19,32,.78));
        animation: rise-in .45s ease-out both;
    }
    .welcome-title {
        margin: 0 0 5px;
        color: #edf0fb;
        font: 700 17px 'Manrope', sans-serif;
    }
    .welcome-copy {
        margin: 0;
        color: #929db5;
        font-size: 13px;
        line-height: 1.65;
    }
    .suggestion-label {
        margin: 1.2rem 0 .55rem;
        color: #838fa8;
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 1.35px;
        text-transform: uppercase;
    }
    div.stButton > button {
        min-height: 44px;
        width: 100%;
        border: 1px solid rgba(151, 164, 204, .15);
        border-radius: 13px;
        background: rgba(21, 28, 44, .76);
        color: #c7cee0;
        font-size: 12px;
        text-align: left;
        transition: border-color .2s ease, background .2s ease, transform .2s ease;
    }
    div.stButton > button:hover {
        transform: translateY(-2px);
        border-color: rgba(151, 133, 255, .48);
        background: rgba(45, 41, 79, .58);
        color: #f0edff;
    }
    div.stButton > button:active:not(:disabled) {
        transform: translateY(0);
        border-color: #9274ff;
        background: rgba(45, 41, 79, .78);
    }
    div.stButton > button:focus {
        border-color: #9274ff;
        box-shadow: 0 0 0 2px rgba(146,116,255,.18);
    }
    div.stButton > button:focus-visible {
        outline: 2px solid #b5a4ff;
        outline-offset: 2px;
    }
    div.stButton > button:disabled {
        border-color: rgba(151, 164, 204, .1);
        background: rgba(21, 28, 44, .45);
        color: #77839b;
        cursor: not-allowed;
        opacity: .75;
        transform: none;
    }
    .message-row {
        display: flex;
        align-items: flex-start;
        gap: 11px;
        margin: 20px 0;
        animation: rise-in .3s ease-out both;
    }
    .user-row {
        flex-direction: row-reverse;
    }
    .avatar {
        display: grid;
        width: 31px;
        height: 31px;
        flex: 0 0 31px;
        place-items: center;
        border-radius: 11px;
        font-size: 9px;
        font-weight: 800;
        letter-spacing: .3px;
    }
    .assistant-avatar {
        border: 1px solid rgba(154, 131, 255, .32);
        background: linear-gradient(140deg, rgba(125,94,255,.30), rgba(70,132,255,.18));
        color: #d3c7ff;
    }
    .user-avatar {
        border: 1px solid rgba(112, 163, 225, .22);
        background: rgba(71, 126, 181, .17);
        color: #a8d1ff;
    }
    .bubble {
        max-width: min(82%, 790px);
        padding: 14px 17px;
        border: 1px solid var(--line);
        border-radius: 4px 16px 16px 16px;
        color: #dce1ef;
        font-size: 14px;
        line-height: 1.75;
        white-space: pre-wrap;
        overflow-wrap: anywhere;
    }
    .assistant-bubble {
        background: linear-gradient(135deg, rgba(24,30,47,.9), rgba(17,24,39,.88));
        box-shadow: 0 10px 28px rgba(0,0,0,.1);
    }
    .user-bubble {
        border-color: rgba(105, 140, 230, .2);
        border-radius: 16px 4px 16px 16px;
        background: linear-gradient(135deg, rgba(67,63,131,.54), rgba(37,66,103,.55));
        color: #f0f1ff;
    }
    .source-card {
        margin: 8px 0 12px;
        padding: 13px 15px;
        border: 1px solid rgba(151, 164, 204, .13);
        border-radius: 13px;
        background: rgba(255,255,255,.025);
    }
    .source-heading {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 7px;
        margin-bottom: 7px;
        font-size: 11px;
    }
    .source-number { color: #ad99ff; font-weight: 700; }
    .source-name { color: #dce1f0; font-weight: 600; }
    .source-detail { color: #7f8aa3; }
    .source-snippet {
        color: #9da8be;
        font-size: 12px;
        line-height: 1.65;
        white-space: pre-wrap;
        overflow-wrap: anywhere;
    }
    [data-testid="stExpander"] {
        margin: 0 0 1rem;
        border: 1px solid var(--line);
        border-radius: 13px;
        background: rgba(15, 21, 34, .72);
    }
    [data-testid="stExpander"] summary {
        color: #c6cce0;
        font-size: 12px;
    }
    [data-testid="stTextInput"] [data-baseweb="input"],
    [data-testid="stTextArea"] [data-baseweb="textarea"],
    [data-testid="stChatInput"] {
        border: 1px solid var(--field-border);
        border-radius: 17px;
        background: var(--field-bg);
        color: var(--field-text);
        transition: border-color .18s ease, box-shadow .18s ease, background .18s ease;
    }
    [data-testid="stTextInput"] input,
    [data-testid="stTextArea"] textarea,
    [data-testid="stChatInput"] textarea {
        background: transparent !important;
        color: var(--field-text) !important;
        -webkit-text-fill-color: var(--field-text);
        caret-color: var(--field-focus);
        font-family: inherit;
        font-size: 14px;
    }
    [data-testid="stTextInput"] input::placeholder,
    [data-testid="stTextArea"] textarea::placeholder,
    [data-testid="stChatInput"] textarea::placeholder {
        color: var(--field-placeholder) !important;
        -webkit-text-fill-color: var(--field-placeholder);
        opacity: 1;
    }
    [data-testid="stTextInput"] input::selection,
    [data-testid="stTextArea"] textarea::selection,
    [data-testid="stChatInput"] textarea::selection {
        color: #fff;
        background: rgba(148, 116, 255, .48);
    }
    [data-testid="stTextInput"] [data-baseweb="input"]:hover,
    [data-testid="stTextArea"] [data-baseweb="textarea"]:hover,
    [data-testid="stChatInput"]:hover {
        border-color: rgba(168, 144, 255, .72);
    }
    [data-testid="stTextInput"] [data-baseweb="input"]:active,
    [data-testid="stTextArea"] [data-baseweb="textarea"]:active,
    [data-testid="stChatInput"]:active > div {
        border-color: var(--field-focus) !important;
    }
    [data-testid="stTextInput"]:focus-within [data-baseweb="input"],
    [data-testid="stTextArea"]:focus-within [data-baseweb="textarea"],
    [data-testid="stChatInput"]:focus-within {
        border-color: var(--field-focus);
        box-shadow: 0 0 0 3px rgba(137, 109, 255, .2);
    }
    [data-testid="stTextInput"] input:disabled,
    [data-testid="stTextArea"] textarea:disabled,
    [data-testid="stChatInput"] textarea:disabled {
        color: #a0a9bc !important;
        -webkit-text-fill-color: #a0a9bc;
        cursor: not-allowed;
        opacity: .72;
    }
    [data-testid="stChatInput"] {
        border-radius: 17px;
        box-shadow: 0 12px 40px rgba(0,0,0,.28), 0 0 0 1px rgba(255,255,255,.015);
    }
    [data-testid="stChatInput"] > div {
        border: 1px solid var(--field-border) !important;
        border-radius: 17px !important;
        background: var(--field-bg) !important;
    }
    [data-testid="stChatInput"]:focus-within > div {
        border-color: var(--field-focus) !important;
    }
    [data-testid="stBottom"] > div {
        background: linear-gradient(180deg, rgba(8, 11, 20, .04), rgba(8, 11, 20, .96) 38%) !important;
        backdrop-filter: blur(12px);
    }
    [data-testid="stFileUploader"] section {
        border: 1px dashed rgba(151, 164, 204, .25);
        border-radius: 13px;
        background: rgba(255,255,255,.02);
    }
    [data-testid="stFileUploaderDropzoneInstructions"],
    [data-testid="stFileUploaderDropzoneInstructions"] * {
        color: #fff !important;
        -webkit-text-fill-color: #fff;
        opacity: 1 !important;
    }
    [data-testid="stFileUploaderDropzone"] button {
        border: 1px solid rgba(187, 190, 245, .2) !important;
        border-radius: 10px !important;
        background: rgba(255, 255, 255, .08) !important;
        color: var(--field-text) !important;
    }
    [data-testid="stFileUploaderDropzone"] button span {
        color: inherit !important;
        -webkit-text-fill-color: inherit;
    }
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
        color: #b6bfd2 !important;
        opacity: 1 !important;
    }
    [data-testid="stSelectbox"] [data-baseweb="select"] > div,
    [data-testid="stSelectbox"] .react-aria-ComboBox > div {
        border: 1px solid var(--field-border);
        background: var(--field-bg) !important;
        color: var(--field-text) !important;
    }
    [data-testid="stSelectbox"] [data-baseweb="select"] input,
    [data-testid="stSelectbox"] .react-aria-ComboBox input {
        color: var(--field-text) !important;
        -webkit-text-fill-color: var(--field-text);
    }
    [data-testid="stSlider"] { color: #d5daea; }
    [data-testid="stAlert"] {
        border-radius: 13px;
    }
    .footer-note {
        margin-top: 2rem;
        color: #657189;
        font-size: 11px;
        text-align: center;
    }
    @keyframes rise-in {
        from { opacity: 0; transform: translateY(8px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @media (max-width: 700px) {
        .block-container { padding: 1rem 1rem 4rem; }
        .hero { border-radius: 19px; }
        .hero h1 { letter-spacing: -1px; }
        .hero-copy { font-size: 13px; }
        .bubble { max-width: 88%; padding: 12px 13px; font-size: 13px; }
        .message-row { gap: 8px; }
        .avatar { width: 28px; height: 28px; flex-basis: 28px; }
        .section-hint { display: none; }
    }
    @media (prefers-reduced-motion: reduce) {
        *, *:before, *:after {
            animation-duration: .01ms !important;
            animation-iteration-count: 1 !important;
            scroll-behavior: auto !important;
            transition-duration: .01ms !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


with st.sidebar:
    st.markdown(
        """
        <div class="brand-lockup">
            <div class="brand-mark">✦</div>
            <div>
                <div class="brand-name">lingo</div>
                <div class="brand-caption">Russian learning AI</div>
            </div>
        </div>
        <div class="sidebar-heading">Learning setup</div>
        """,
        unsafe_allow_html=True,
    )

    st.selectbox("Your level", CEFR_LEVELS, key="cefr_level")
    st.selectbox(
        "Execution engine",
        list(AVAILABLE_ENGINES),
        key="execution_engine",
        help="Choose which independent execution engine handles your next request.",
    )
    st.slider("Sources to retrieve", min_value=1, max_value=10, key="top_k")

    st.markdown('<div class="sidebar-heading">Knowledge library</div>', unsafe_allow_html=True)
    uploaded_files = st.file_uploader(
        "Add your Russian study materials",
        type=SUPPORTED_UPLOADS,
        accept_multiple_files=True,
        help="PDF, Word, text, Markdown, CSV, JSON, or HTML",
    )
    st.caption("Your files are indexed for this session and are not uploaded to a shared corpus.")

    if uploaded_files:
        new_uploads = []
        for uploaded_file in uploaded_files:
            digest = hashlib.sha256(uploaded_file.getvalue()).hexdigest()
            if digest not in st.session_state.uploaded_digests:
                new_uploads.append((uploaded_file, digest))

        if new_uploads:
            with st.spinner("Reading and indexing study materials…"):
                for uploaded_file, digest in new_uploads:
                    try:
                        documents = _load_uploaded_file(uploaded_file)
                        if not documents:
                            st.warning(f"No readable text found in {uploaded_file.name}.")
                            continue

                        if st.session_state.rag_pipeline is not None:
                            st.session_state.rag_pipeline.add_documents(documents)
                        else:
                            st.session_state.pending_documents.extend(documents)

                        st.session_state.uploaded_digests.add(digest)
                        st.session_state.uploaded_names.append(uploaded_file.name)
                    except Exception as exc:
                        st.error(f"Could not add {uploaded_file.name}. Details: {exc}")

    indexed_count = len(st.session_state.uploaded_names)
    if indexed_count:
        st.markdown(
            f'<div class="status-line"><span class="status-dot"></span>'
            f'{indexed_count} file{"s" if indexed_count != 1 else ""} ready for this session</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="status-line"><span class="status-dot offline"></span>'
            'No study files added yet</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="sidebar-heading">Russian audio</div>', unsafe_allow_html=True)
    audio_upload = st.file_uploader(
        "Transcribe Russian speech",
        type=["wav", "mp3", "m4a", "flac", "ogg", "webm"],
        key="lingo_audio_upload",
        help="Uses Whisper-Fine with openai/whisper-large-v3.",
    )
    if audio_upload is not None:
        if st.session_state.whisper_file_name != audio_upload.name:
            try:
                whisper = _get_whisper_service(
                    settings.whisper_model,
                    settings.whisper_adapter,
                    settings.whisper_device,
                    settings.whisper_max_upload_mb,
                )
                with st.spinner("Transcribing Russian audio…"):
                    transcript = whisper.transcribe(
                        audio_upload.name,
                        audio_upload.getvalue(),
                    )
                st.session_state.whisper_file_name = audio_upload.name
                st.session_state.audio_transcript = transcript
            except WhisperValidationError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Audio transcription failed: {type(exc).__name__}")

    if st.session_state.audio_transcript:
        st.text_area(
            "Transcription preview",
            value=st.session_state.audio_transcript,
            key="audio_transcription_preview",
            height=100,
        )
        if st.button("Send transcription to Lingo", use_container_width=True):
            st.session_state.pending_audio_text = st.session_state.audio_transcript
            st.rerun()

    st.markdown('<div class="sidebar-heading">Assistant status</div>', unsafe_allow_html=True)
    selected_engine = st.session_state.execution_engine
    if selected_engine == CREWAI_ENGINE:
        key_ready = bool(settings.crewai_api_key or settings.openrouter_api_key)
        model_name = _escape(settings.crewai_llm_model or settings.openrouter_model)
    else:
        key_ready = bool(settings.openrouter_api_key)
        model_name = _escape(settings.openrouter_model)
    st.markdown(
        f"""
        <div class="sidebar-card">
            <div class="status-line">
                <span class="status-dot {' ' if key_ready else 'offline'}"></span>
                {"AI provider configured" if key_ready else "AI provider needs an API key"}
            </div>
            <div>Model · {model_name}</div>
            <div style="margin-top:5px;color:#7f8aa3">Local multilingual retrieval</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sidebar-heading">About</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="sidebar-card">
            Ask in Russian or English. Lingo grounds its explanations in retrieved
            study materials and adapts the wording to your CEFR level.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("")
    if st.button("＋  New conversation", use_container_width=True):
        st.session_state.chat_history = []


st.markdown(
    """
    <section class="hero">
        <div class="hero-kicker"><span></span> Your personal Russian tutor</div>
        <h1>Learn Russian with<br><em>clarity and confidence.</em></h1>
        <p class="hero-copy">
            Ask about grammar, vocabulary, and everyday expressions. Get thoughtful,
            level-aware explanations grounded in your learning materials.
        </p>
        <div class="hero-tags">
            <span class="hero-tag">CEFR-aware</span>
            <span class="hero-tag">Evidence-grounded</span>
            <span class="hero-tag">Russian · English</span>
        </div>
    </section>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="section-topline">
        <div class="section-title">Your learning conversation</div>
        <div class="section-hint">Ask a question to get started</div>
    </div>
    """,
    unsafe_allow_html=True,
)

suggested_question = None
if not st.session_state.chat_history:
    st.markdown(
        """
        <div class="welcome-card">
            <p class="welcome-title">Добро пожаловать! Ready when you are.</p>
            <p class="welcome-copy">
                Explore a grammar point, ask for a translation, or add your own study
                notes in the sidebar for answers grounded in your materials.
            </p>
        </div>
        <div class="suggestion-label">Try asking</div>
        """,
        unsafe_allow_html=True,
    )
    suggestion_columns = st.columns(2)
    for index, suggestion in enumerate(SUGGESTED_QUESTIONS):
        with suggestion_columns[index % 2]:
            if st.button(suggestion, key=f"suggestion_{index}", use_container_width=True):
                suggested_question = suggestion

for entry in st.session_state.chat_history:
    _render_message(
        entry["role"],
        entry["content"],
        entry.get("agents") if entry["role"] == "assistant" else None,
        entry.get("engine") if entry["role"] == "assistant" else None,
    )
    if entry["role"] == "assistant":
        _render_sources(entry.get("citations", []), entry.get("sources", []))

if suggested_question:
    _answer_question(suggested_question, settings)

if st.session_state.pending_audio_text:
    audio_text = st.session_state.pending_audio_text
    st.session_state.pending_audio_text = None
    _answer_question(audio_text, settings)

question = st.chat_input("Ask in English or Russian…")
if question:
    _answer_question(question, settings)

st.markdown(
    '<div class="footer-note">Lingo · Russian learning, one clear answer at a time</div>',
    unsafe_allow_html=True,
)
