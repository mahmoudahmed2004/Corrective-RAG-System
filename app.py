"""Streamlit interface for the Corrective Course Q&A RAG system."""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from src.app_helpers import (
    new_session_workspace,
    reset_workspace,
    resolve_api_key,
    save_uploaded_files,
)
from src.config import DEFAULT_GEMINI_MODEL, RETRIEVAL_K
from src.corrective_rag import (
    CorrectiveRAGPipeline,
    GeminiRAGActions,
    PipelineResult,
)
from src.ingestion import load_documents, split_documents
from src.vector_store import (
    build_vector_store,
    close_vector_store,
    create_embedding_model,
    fingerprint_files,
)


st.set_page_config(
    page_title="Corrective Course Q&A",
    page_icon="✓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@500&family=Source+Sans+3:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {
        --ink: #172033;
        --muted: #65718a;
        --cobalt: #3157d5;
        --cobalt-soft: #e9edff;
        --teal: #0f8b8d;
        --amber: #e79b2f;
        --paper: #f4f7fb;
        --surface: #ffffff;
        --line: #dce3f0;
    }

    .stApp {
        background:
            radial-gradient(circle at 78% 0%, rgba(49,87,213,.08), transparent 28rem),
            var(--paper);
        color: var(--ink);
        font-family: "Source Sans 3", sans-serif;
    }

    header[data-testid="stHeader"] {
        height: 0;
        min-height: 0;
        background: transparent;
    }

    [data-testid="stToolbar"],
    [data-testid="stDecoration"],
    #MainMenu {
        display: none !important;
    }

    [data-testid="stMainBlockContainer"] {
        padding-top: 2rem;
        padding-bottom: 7rem;
    }

    h1, h2, h3, [data-testid="stHeadingWithActionElements"] {
        font-family: "Space Grotesk", sans-serif;
        letter-spacing: -0.035em;
        color: var(--ink);
    }

    [data-testid="stSidebar"] {
        width: 320px !important;
        min-width: 320px !important;
        background: #121b2f;
        border-right: 1px solid #27334d;
    }

    [data-testid="stSidebar"] * {
        color: #edf2ff;
    }

    [data-testid="stSidebar"] .stCaption,
    [data-testid="stSidebar"] small {
        color: #aebad3 !important;
    }

    [data-testid="stSidebar"] input {
        color: #f7f9ff !important;
        -webkit-text-fill-color: #f7f9ff;
        background: #0d1527;
    }

    [data-testid="stSidebar"] [data-testid="stFileUploader"] {
        background: #0d1527;
        border-radius: 14px;
    }

    [data-testid="stSidebarContent"] {
        padding-top: 1.5rem;
    }

    [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
        background: #0d1527;
        border: 1px dashed #53617e;
        border-radius: 12px;
    }

    [data-testid="stSidebar"]
    [data-testid="stFileUploaderDropzoneInstructions"] span,
    [data-testid="stSidebar"]
    [data-testid="stFileUploaderDropzoneInstructions"] small {
        color: #aebad3 !important;
        -webkit-text-fill-color: #aebad3;
    }

    [data-testid="stSidebar"] [data-testid="stFileUploaderFile"],
    [data-testid="stSidebar"] [data-testid="stFileChip"] {
        background: #202a40;
        color: #f7f9ff;
        border: 1px solid #34415d;
        border-radius: 10px;
    }

    [data-testid="stFileUploaderFileName"],
    [data-testid="stFileChipName"] {
        color: #f7f9ff !important;
        -webkit-text-fill-color: #f7f9ff;
        white-space: normal !important;
        overflow-wrap: anywhere;
        line-height: 1.25;
    }

    [data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {
        background: #e5484d;
        color: #ffffff !important;
        border-color: #e5484d;
    }

    [data-testid="stSidebar"] [data-testid="stBaseButton-primary"]:hover {
        background: #ce343a;
        border-color: #ce343a;
    }

    [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {
        background: #202a40;
        color: #ffffff !important;
        border-color: #46516a;
    }

    [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover {
        background: #2a3650;
        border-color: #6a7897;
    }

    .hero-panel {
        border: 1px solid var(--line);
        border-left: 5px solid var(--cobalt);
        border-radius: 18px;
        padding: 1.15rem 1.35rem;
        background: rgba(255,255,255,.86);
        box-shadow: 0 12px 38px rgba(36,54,94,.07);
        margin-bottom: 1.2rem;
    }

    .hero-eyebrow, .trace-label {
        font-family: "IBM Plex Mono", monospace;
        font-size: .73rem;
        letter-spacing: .09em;
        text-transform: uppercase;
        color: var(--cobalt);
    }

    .hero-copy {
        color: var(--muted);
        max-width: 68ch;
        margin-top: .35rem;
        line-height: 1.55;
    }

    .decision-rail {
        display: flex;
        align-items: center;
        gap: .45rem;
        flex-wrap: wrap;
        margin-top: .8rem;
    }

    .decision-step {
        font-family: "IBM Plex Mono", monospace;
        font-size: .72rem;
        padding: .32rem .55rem;
        border-radius: 999px;
        color: #23304b;
        background: var(--cobalt-soft);
        border: 1px solid #ced7ff;
    }

    .decision-arrow {
        color: #8d9ab3;
    }

    .source-card {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 12px;
        padding: .72rem .85rem;
        margin: .4rem 0;
        box-shadow: 0 5px 18px rgba(36,54,94,.04);
    }

    .source-index {
        color: var(--teal);
        font-family: "IBM Plex Mono", monospace;
        font-size: .7rem;
        margin-right: .5rem;
    }

    .empty-state {
        border: 1px dashed #b9c4d9;
        border-radius: 16px;
        padding: 1.1rem;
        background: rgba(255,255,255,.48);
        color: var(--muted);
    }

    .stButton > button {
        border-radius: 10px;
        font-family: "Source Sans 3", sans-serif;
        font-weight: 600;
    }

    [data-testid="stMainBlockContainer"] [data-testid="stBaseButton-secondary"],
    [data-testid="stMainBlockContainer"] .stButton > button {
        min-height: 3rem;
        background: #ffffff;
        color: #172033 !important;
        -webkit-text-fill-color: #172033;
        border: 1px solid #cbd5e6;
        box-shadow: 0 4px 14px rgba(36,54,94,.05);
    }

    [data-testid="stMainBlockContainer"] [data-testid="stBaseButton-secondary"]:hover,
    [data-testid="stMainBlockContainer"] .stButton > button:hover {
        color: #233f9e !important;
        -webkit-text-fill-color: #233f9e;
        background: #eef2ff;
        border-color: #94a6e7;
    }

    [data-testid="stStatusWidget"] {
        background: #ffffff;
        color: #172033;
        border: 1px solid #d5deec;
        border-radius: 12px;
        box-shadow: 0 6px 18px rgba(36,54,94,.05);
    }

    [data-testid="stStatusWidget"] p,
    [data-testid="stStatusWidget"] summary {
        color: #526079 !important;
        -webkit-text-fill-color: #526079;
    }

    [data-testid="stChatMessage"] {
        color: #172033;
    }

    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p {
        color: #172033 !important;
        -webkit-text-fill-color: #172033;
        unicode-bidi: plaintext;
        text-align: start;
    }

    [data-testid="stBottom"] {
        background: rgba(244,247,251,.96);
        border-top: 1px solid #dce3f0;
        backdrop-filter: blur(10px);
    }

    [data-testid="stChatInput"] {
        background: #ffffff;
        color: #172033;
        border: 1px solid #b9c5da;
        border-radius: 12px;
        box-shadow: 0 8px 24px rgba(36,54,94,.09);
    }

    [data-testid="stChatInput"] textarea {
        color: #172033 !important;
        -webkit-text-fill-color: #172033;
        unicode-bidi: plaintext;
        text-align: start;
        caret-color: #3157d5;
    }

    [data-testid="stChatInput"] textarea::placeholder {
        color: #65718a !important;
        -webkit-text-fill-color: #65718a;
        opacity: 1;
    }

    [data-testid="stChatInputSubmitButton"] {
        color: #ffffff !important;
        background: #3157d5 !important;
        border-radius: 10px !important;
    }

    [data-testid="stChatInputSubmitButton"]:disabled {
        color: #7c879e !important;
        background: #d5dbea !important;
    }

    .stButton > button:focus-visible,
    textarea:focus-visible,
    input:focus-visible {
        outline: 3px solid rgba(49,87,213,.3) !important;
        outline-offset: 2px;
    }

    @media (prefers-reduced-motion: reduce) {
        * { scroll-behavior: auto !important; transition: none !important; }
    }

    @media (max-width: 768px) {
        [data-testid="stSidebar"] {
            width: min(320px, 85vw) !important;
            min-width: min(320px, 85vw) !important;
        }

        [data-testid="stMainBlockContainer"] {
            padding: 1rem 1rem 7rem;
        }

        [data-testid="stMainBlockContainer"] [data-testid="stHorizontalBlock"] {
            flex-direction: column;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

STYLE_PATH = Path(__file__).parent / "assets" / "chatgpt-theme.css"


def load_ui_theme() -> None:
    css = STYLE_PATH.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


load_ui_theme()


EVENT_LABELS = {
    "retrieval_1": "01 · Retrieving the first context set",
    "evaluation_1": "02 · Verifying the first context set",
    "rewrite": "03 · Rewriting the query once",
    "retrieval_2": "04 · Retrieving with the corrected query",
    "evaluation_2": "05 · Verifying the corrected context",
    "generation": "06 · Generating from verified context",
    "fallback": "06 · No verified answer found",
}

EXAMPLE_QUESTIONS = (
    "What are the prerequisites for this course?",
    "Explain the main concept from the uploaded lesson.",
    "How is the final project evaluated?",
)

SESSION_DEFAULTS = {
    "messages": [],
    "workspace": None,
    "vector_store": None,
    "retriever": None,
    "file_fingerprint": None,
    "file_count": 0,
    "chunk_count": 0,
    "ingestion_issues": [],
    "pending_question": None,
}


@st.cache_resource(show_spinner="Loading the local embedding model…")
def get_embedding_model():
    return create_embedding_model()


def initialize_state() -> None:
    for key, value in SESSION_DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value.copy() if isinstance(value, list) else value


def configured_secrets() -> dict:
    try:
        return st.secrets.to_dict()
    except Exception:
        return {}


def clear_knowledge_state() -> None:
    workspace = st.session_state.get("workspace")
    vector_store = st.session_state.get("vector_store")
    for key in (
        "workspace",
        "vector_store",
        "retriever",
        "file_fingerprint",
    ):
        st.session_state[key] = None
    st.session_state.file_count = 0
    st.session_state.chunk_count = 0
    st.session_state.ingestion_issues = []
    close_vector_store(vector_store)
    if workspace:
        reset_workspace(Path(workspace))


def process_uploads(uploads) -> None:
    if not uploads:
        st.sidebar.warning("Choose at least one supported course file.")
        return

    candidate_workspace = new_session_workspace()
    candidate_store = None
    upload_directory = candidate_workspace / "uploads"
    try:
        paths = save_uploaded_files(uploads, upload_directory)
        fingerprint = fingerprint_files(paths)
        if (
            fingerprint == st.session_state.file_fingerprint
            and st.session_state.retriever is not None
        ):
            reset_workspace(candidate_workspace)
            st.sidebar.info("These files are already indexed.")
            return

        ingestion = load_documents(paths)
        chunks = split_documents(ingestion.documents)
        if not chunks:
            details = "; ".join(
                f"{issue.filename}: {issue.message}"
                for issue in ingestion.issues
            )
            raise ValueError(details or "No usable text was found.")

        candidate_store = build_vector_store(
            chunks,
            candidate_workspace / "chroma",
            get_embedding_model(),
        )
        previous_workspace = st.session_state.get("workspace")
        previous_store = st.session_state.get("vector_store")
        close_vector_store(previous_store)
        if previous_workspace:
            reset_workspace(Path(previous_workspace))
        st.session_state.workspace = str(candidate_workspace)
        st.session_state.vector_store = candidate_store
        st.session_state.retriever = candidate_store.as_retriever(
            search_kwargs={"k": RETRIEVAL_K}
        )
        st.session_state.file_fingerprint = fingerprint
        st.session_state.file_count = ingestion.files_processed
        st.session_state.chunk_count = len(chunks)
        st.session_state.ingestion_issues = ingestion.issues
        st.sidebar.success(
            f"Indexed {ingestion.files_processed} file(s) into "
            f"{len(chunks)} chunks."
        )
        for issue in ingestion.issues:
            st.sidebar.warning(f"{issue.filename}: {issue.message}")
    except Exception as exc:
        close_vector_store(candidate_store)
        if candidate_workspace.exists():
            reset_workspace(candidate_workspace)
        st.sidebar.error(f"Documents were not indexed: {exc}")


def render_sources(result: PipelineResult) -> None:
    if not result.sources:
        return
    st.markdown("#### Sources")
    for index, source in enumerate(result.sources, start=1):
        st.markdown(
            (
                '<div class="source-card">'
                f'<span class="source-index">SOURCE {index:02d}</span>'
                f"{source.label}"
                "</div>"
            ),
            unsafe_allow_html=True,
        )


def render_trace(result: PipelineResult) -> None:
    with st.expander("Pipeline details", expanded=False):
        first, second = st.columns(2)
        first.markdown("**Original query**")
        first.code(result.original_query, language=None)
        first.markdown("**First evaluation**")
        first.write(
            "Relevant" if result.first_evaluation.relevant else "Not relevant"
        )
        first.caption(result.first_evaluation.reason)
        second.metric("Retrieval attempts", result.retrieval_attempts)
        if result.rewritten_query:
            second.markdown("**Rewritten query**")
            second.code(result.rewritten_query, language=None)
        if result.second_evaluation:
            second.markdown("**Second evaluation**")
            second.write(
                "Relevant"
                if result.second_evaluation.relevant
                else "Not relevant"
            )
            second.caption(result.second_evaluation.reason)


def render_assistant_result(result: PipelineResult) -> None:
    st.markdown(result.answer)
    render_sources(result)
    render_trace(result)


initialize_state()

st.markdown(
    """
    <div class="hero-panel">
      <div class="hero-eyebrow">Project 4.2 · verified retrieval</div>
      <div class="hero-copy">
        Upload course material, ask a question, and inspect whether the system
        answered directly or corrected the search first.
      </div>
      <div class="decision-rail" aria-label="Corrective RAG stages">
        <span class="decision-step">01 RETRIEVE</span>
        <span class="decision-arrow">→</span>
        <span class="decision-step">02 VERIFY</span>
        <span class="decision-arrow">→</span>
        <span class="decision-step">03 CORRECT</span>
        <span class="decision-arrow">→</span>
        <span class="decision-step">04 ANSWER</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.title("Corrective Course Q&A")
st.caption(
    "Answers stay grounded in uploaded PDF, DOCX, TXT, and CSV material."
)

with st.sidebar:
    st.markdown("## Knowledge desk")
    st.caption("Your files stay in a temporary session workspace.")
    model_name = st.text_input(
        "Gemini model",
        value=os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
    )
    if not resolve_api_key(configured_secrets()):
        st.warning(
            "Add GEMINI_API_KEY to .streamlit/secrets.toml, then restart "
            "the app to enable questions."
        )
    uploads = st.file_uploader(
        "Course files",
        type=["pdf", "docx", "txt", "csv"],
        accept_multiple_files=True,
    )
    if st.button(
        "Process documents",
        type="primary",
        use_container_width=True,
    ):
        process_uploads(uploads)

    metric_a, metric_b = st.columns(2)
    metric_a.metric("Files", st.session_state.file_count)
    metric_b.metric("Chunks", st.session_state.chunk_count)

    if st.button("Reset knowledge base", use_container_width=True):
        clear_knowledge_state()
        st.rerun()
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

api_key = resolve_api_key(configured_secrets())
ready = bool(st.session_state.retriever is not None and api_key)

st.markdown("### Try an example")
example_columns = st.columns(len(EXAMPLE_QUESTIONS))
for column, example in zip(example_columns, EXAMPLE_QUESTIONS):
    if column.button(example, use_container_width=True):
        st.session_state.pending_question = example

if not st.session_state.messages:
    st.markdown(
        """
        <div class="empty-state">
          Start by processing course files in the sidebar. The trace will show
          whether the answer came from the first retrieval or a corrected query.
        </div>
        """,
        unsafe_allow_html=True,
    )

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant" and message.get("result"):
            render_assistant_result(message["result"])
        else:
            st.markdown(message["content"])

typed_question = st.chat_input(
    "Ask about the uploaded course material",
    disabled=not ready,
)
question = typed_question or st.session_state.pending_question
st.session_state.pending_question = None

if question:
    if not ready:
        st.warning(
            "Process course files and add GEMINI_API_KEY to "
            ".streamlit/secrets.toml first."
        )
    else:
        st.session_state.messages.append(
            {"role": "user", "content": question}
        )
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            result = None
            with st.status(
                "Running verified retrieval…",
                expanded=True,
            ) as pipeline_status:
                def show_event(event: str) -> None:
                    pipeline_status.write(EVENT_LABELS[event])

                try:
                    actions = GeminiRAGActions(api_key, model_name.strip())
                    pipeline = CorrectiveRAGPipeline(
                        st.session_state.retriever,
                        actions,
                    )
                    result = pipeline.ask(question, on_event=show_event)
                    pipeline_status.update(
                        label="Corrective retrieval complete",
                        state="complete",
                        expanded=False,
                    )
                except Exception as exc:
                    pipeline_status.update(
                        label="The request could not be completed",
                        state="error",
                    )
                    st.error(
                        "Gemini could not complete this request. Check the "
                        f"API key, model access, and free-tier quota. ({exc})"
                    )
            if result is not None:
                render_assistant_result(result)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": result.answer,
                        "result": result,
                    }
                )
