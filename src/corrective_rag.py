"""Explicit one-rewrite Corrective RAG orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol, Sequence

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field, ValidationError

from src.config import DEFAULT_GEMINI_MODEL, FALLBACK_ANSWER
from src.prompts import (
    ANSWER_SYSTEM_PROMPT,
    EVALUATOR_SYSTEM_PROMPT,
    REWRITER_SYSTEM_PROMPT,
)


class EvaluationResult(BaseModel):
    """Structured decision returned by the retrieval evaluator."""

    relevant: bool = Field(
        description="True only when the context can answer the question."
    )
    reason: str = Field(description="A short explanation of the decision.")


@dataclass(frozen=True)
class SourceRecord:
    """One human-readable, deduplicated source location."""

    label: str
    filename: str
    page: int | None
    row: int | None
    paragraph: int | None
    chunk_id: str


@dataclass
class PipelineResult:
    """Final answer plus the corrective trace used by Streamlit."""

    answer: str
    original_query: str
    rewritten_query: str | None
    first_evaluation: EvaluationResult
    second_evaluation: EvaluationResult | None
    retrieval_attempts: int
    sources: list[SourceRecord]


class RetrieverProtocol(Protocol):
    def invoke(self, query: str) -> Sequence[Document]:
        """Retrieve documents for one semantic query."""


class RAGActionsProtocol(Protocol):
    def evaluate(
        self,
        query: str,
        documents: Sequence[Document],
    ) -> EvaluationResult:
        """Judge whether the documents can answer the query."""

    def rewrite(self, query: str) -> str:
        """Return one improved retrieval query."""

    def answer(self, query: str, documents: Sequence[Document]) -> str:
        """Generate a grounded answer from verified documents."""


EventCallback = Callable[[str], None]


def _location_label(metadata: dict) -> str:
    filename = str(
        metadata.get("filename") or metadata.get("source") or "Unknown source"
    )
    if metadata.get("page") is not None:
        return f"{filename} — page {metadata['page']}"
    if metadata.get("row") is not None:
        return f"{filename} — row {metadata['row']}"
    if metadata.get("paragraph") is not None:
        return f"{filename} — paragraph {metadata['paragraph']}"
    return filename


def _format_context(documents: Sequence[Document]) -> str:
    sections = []
    for index, document in enumerate(documents, start=1):
        sections.append(
            f"[Source {index}: {_location_label(document.metadata)}]\n"
            f"{document.page_content.strip()}"
        )
    return "\n\n".join(sections)


def _message_text(value: object) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, BaseMessage):
        content = value.content
    else:
        content = getattr(value, "content", value)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
        return "\n".join(parts).strip()
    return str(content).strip()


class GeminiRAGActions:
    """Gemini-backed evaluator, query rewriter, and answer generator."""

    def __init__(
        self,
        api_key: str,
        model_name: str = DEFAULT_GEMINI_MODEL,
    ) -> None:
        if not api_key.strip():
            raise ValueError("Gemini API key is required.")
        model = ChatGoogleGenerativeAI(
            model=model_name,
            api_key=api_key,
            temperature=None,
            retries=2,
        )
        evaluator_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", EVALUATOR_SYSTEM_PROMPT),
                (
                    "human",
                    "Question:\n{query}\n\nUploaded context:\n{context}",
                ),
            ]
        )
        rewrite_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", REWRITER_SYSTEM_PROMPT),
                ("human", "Original question:\n{query}"),
            ]
        )
        answer_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", ANSWER_SYSTEM_PROMPT),
                (
                    "human",
                    "Question:\n{query}\n\nVerified context:\n{context}",
                ),
            ]
        )
        self._evaluation_chain = evaluator_prompt | model.with_structured_output(
            EvaluationResult
        )
        self._rewrite_chain = rewrite_prompt | model
        self._answer_chain = answer_prompt | model

    def evaluate(
        self,
        query: str,
        documents: Sequence[Document],
    ) -> EvaluationResult:
        result = self._evaluation_chain.invoke(
            {"query": query, "context": _format_context(documents)}
        )
        return EvaluationResult.model_validate(result)

    def rewrite(self, query: str) -> str:
        return _message_text(self._rewrite_chain.invoke({"query": query}))

    def answer(self, query: str, documents: Sequence[Document]) -> str:
        result = self._answer_chain.invoke(
            {"query": query, "context": _format_context(documents)}
        )
        return _message_text(result)


class CorrectiveRAGPipeline:
    """Run retrieval, verification, one optional rewrite, and generation."""

    def __init__(
        self,
        retriever: RetrieverProtocol,
        actions: RAGActionsProtocol,
    ) -> None:
        self.retriever = retriever
        self.actions = actions

    @staticmethod
    def _emit(callback: EventCallback | None, event: str) -> None:
        if callback is not None:
            callback(event)

    def _retrieve(
        self,
        query: str,
        attempt: int,
        callback: EventCallback | None,
    ) -> list[Document]:
        self._emit(callback, f"retrieval_{attempt}")
        return list(self.retriever.invoke(query))

    def _evaluate(
        self,
        query: str,
        documents: Sequence[Document],
        attempt: int,
        callback: EventCallback | None,
    ) -> EvaluationResult:
        self._emit(callback, f"evaluation_{attempt}")
        if not documents:
            return EvaluationResult(
                relevant=False,
                reason="No context was retrieved.",
            )
        try:
            raw_result = self.actions.evaluate(query, documents)
            return EvaluationResult.model_validate(raw_result)
        except (ValidationError, TypeError, ValueError):
            return EvaluationResult(
                relevant=False,
                reason="Invalid evaluator output was treated as not relevant.",
            )

    @staticmethod
    def _sources(documents: Sequence[Document]) -> list[SourceRecord]:
        records: list[SourceRecord] = []
        seen_locations: set[tuple[object, ...]] = set()
        for document in documents:
            metadata = document.metadata
            filename = str(
                metadata.get("filename")
                or metadata.get("source")
                or "Unknown source"
            )
            page = (
                int(metadata["page"])
                if metadata.get("page") is not None
                else None
            )
            row = (
                int(metadata["row"])
                if metadata.get("row") is not None
                else None
            )
            paragraph = (
                int(metadata["paragraph"])
                if metadata.get("paragraph") is not None
                else None
            )
            location = (filename, page, row, paragraph)
            if location in seen_locations:
                continue
            seen_locations.add(location)
            records.append(
                SourceRecord(
                    label=_location_label(metadata),
                    filename=filename,
                    page=page,
                    row=row,
                    paragraph=paragraph,
                    chunk_id=str(metadata.get("chunk_id", "")),
                )
            )
        return records

    def _answer(
        self,
        original_query: str,
        rewritten_query: str | None,
        first_evaluation: EvaluationResult,
        second_evaluation: EvaluationResult | None,
        documents: Sequence[Document],
        attempts: int,
        callback: EventCallback | None,
    ) -> PipelineResult:
        self._emit(callback, "generation")
        answer = self.actions.answer(original_query, documents).strip()
        sources = self._sources(documents)
        if not answer:
            answer = FALLBACK_ANSWER
            sources = []
        return PipelineResult(
            answer=answer,
            original_query=original_query,
            rewritten_query=rewritten_query,
            first_evaluation=first_evaluation,
            second_evaluation=second_evaluation,
            retrieval_attempts=attempts,
            sources=sources,
        )

    def ask(
        self,
        query: str,
        on_event: EventCallback | None = None,
    ) -> PipelineResult:
        clean_query = query.strip()
        if not clean_query:
            raise ValueError("Question cannot be empty.")

        first_documents = self._retrieve(clean_query, 1, on_event)
        first_evaluation = self._evaluate(
            clean_query,
            first_documents,
            1,
            on_event,
        )
        if first_evaluation.relevant:
            return self._answer(
                clean_query,
                None,
                first_evaluation,
                None,
                first_documents,
                1,
                on_event,
            )

        self._emit(on_event, "rewrite")
        rewritten_query = self.actions.rewrite(clean_query).strip() or clean_query
        second_documents = self._retrieve(rewritten_query, 2, on_event)
        second_evaluation = self._evaluate(
            rewritten_query,
            second_documents,
            2,
            on_event,
        )
        if second_evaluation.relevant:
            return self._answer(
                clean_query,
                rewritten_query,
                first_evaluation,
                second_evaluation,
                second_documents,
                2,
                on_event,
            )

        self._emit(on_event, "fallback")
        return PipelineResult(
            answer=FALLBACK_ANSWER,
            original_query=clean_query,
            rewritten_query=rewritten_query,
            first_evaluation=first_evaluation,
            second_evaluation=second_evaluation,
            retrieval_attempts=2,
            sources=[],
        )
