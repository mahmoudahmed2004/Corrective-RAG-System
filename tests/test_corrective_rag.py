from collections import deque

import pytest
from langchain_core.documents import Document

from src.config import FALLBACK_ANSWER
from src.corrective_rag import CorrectiveRAGPipeline, EvaluationResult
from src.prompts import ANSWER_SYSTEM_PROMPT


def document(
    text: str,
    *,
    filename: str = "lesson.pdf",
    page: int | None = 2,
    chunk_id: str = "chunk-1",
) -> Document:
    metadata = {"filename": filename, "file_type": "pdf", "chunk_id": chunk_id}
    if page is not None:
        metadata["page"] = page
    return Document(page_content=text, metadata=metadata)


class FakeRetriever:
    def __init__(self, responses):
        self.responses = deque(responses)
        self.queries = []

    def invoke(self, query):
        self.queries.append(query)
        return self.responses.popleft()


class FakeActions:
    def __init__(
        self,
        evaluations,
        *,
        rewritten_query="improved retrieval query",
        answer="grounded answer",
    ):
        self.evaluations = deque(evaluations)
        self.rewritten_query = rewritten_query
        self.generated_answer = answer
        self.evaluate_calls = 0
        self.rewrite_calls = 0
        self.answer_calls = 0

    def evaluate(self, query, documents):
        self.evaluate_calls += 1
        return self.evaluations.popleft()

    def rewrite(self, query):
        self.rewrite_calls += 1
        return self.rewritten_query

    def answer(self, query, documents):
        self.answer_calls += 1
        return self.generated_answer


def test_relevant_first_context_answers_without_rewrite():
    retriever = FakeRetriever([[document("answer")]])
    actions = FakeActions(
        [EvaluationResult(relevant=True, reason="The answer is present.")]
    )

    result = CorrectiveRAGPipeline(retriever, actions).ask("question")

    assert result.answer == "grounded answer"
    assert result.rewritten_query is None
    assert result.retrieval_attempts == 1
    assert actions.rewrite_calls == 0
    assert retriever.queries == ["question"]
    assert result.sources[0].label == "lesson.pdf — page 2"


def test_irrelevant_first_context_rewrites_then_answers():
    retriever = FakeRetriever(
        [[document("weak")], [document("verified", page=4)]]
    )
    actions = FakeActions(
        [
            EvaluationResult(relevant=False, reason="Too weak."),
            EvaluationResult(relevant=True, reason="Contains the answer."),
        ]
    )

    result = CorrectiveRAGPipeline(retriever, actions).ask("original question")

    assert result.answer == "grounded answer"
    assert result.rewritten_query == "improved retrieval query"
    assert result.retrieval_attempts == 2
    assert actions.rewrite_calls == 1
    assert retriever.queries == [
        "original question",
        "improved retrieval query",
    ]
    assert result.sources[0].label == "lesson.pdf — page 4"


def test_second_irrelevant_context_returns_strict_fallback():
    actions = FakeActions(
        [
            EvaluationResult(relevant=False, reason="weak"),
            EvaluationResult(relevant=False, reason="still weak"),
        ]
    )
    result = CorrectiveRAGPipeline(
        FakeRetriever([[document("weak")], [document("weak again")]]),
        actions,
    ).ask("question")

    assert result.answer == FALLBACK_ANSWER
    assert result.retrieval_attempts == 2
    assert actions.rewrite_calls == 1
    assert actions.answer_calls == 0
    assert result.sources == []


def test_empty_first_retrieval_rewrites_without_calling_evaluator():
    actions = FakeActions(
        [EvaluationResult(relevant=False, reason="second result is weak")]
    )

    result = CorrectiveRAGPipeline(
        FakeRetriever([[], [document("weak")]]),
        actions,
    ).ask("question")

    assert result.answer == FALLBACK_ANSWER
    assert result.first_evaluation.relevant is False
    assert result.first_evaluation.reason == "No context was retrieved."
    assert actions.evaluate_calls == 1
    assert actions.rewrite_calls == 1


def test_malformed_evaluation_is_treated_as_not_relevant():
    actions = FakeActions(
        [
            {"relevant": "maybe"},
            EvaluationResult(relevant=True, reason="verified"),
        ]
    )

    result = CorrectiveRAGPipeline(
        FakeRetriever([[document("first")], [document("second")]]),
        actions,
    ).ask("question")

    assert result.first_evaluation.relevant is False
    assert "invalid" in result.first_evaluation.reason.lower()
    assert result.answer == "grounded answer"
    assert actions.rewrite_calls == 1


def test_blank_query_is_rejected_before_retrieval():
    retriever = FakeRetriever([])
    actions = FakeActions([])

    with pytest.raises(ValueError, match="Question cannot be empty"):
        CorrectiveRAGPipeline(retriever, actions).ask("   ")

    assert retriever.queries == []


def test_pipeline_emits_visible_events_in_order():
    events = []
    actions = FakeActions(
        [
            EvaluationResult(relevant=False, reason="weak"),
            EvaluationResult(relevant=True, reason="verified"),
        ]
    )

    CorrectiveRAGPipeline(
        FakeRetriever([[document("first")], [document("second")]]),
        actions,
    ).ask("question", on_event=events.append)

    assert events == [
        "retrieval_1",
        "evaluation_1",
        "rewrite",
        "retrieval_2",
        "evaluation_2",
        "generation",
    ]


def test_sources_are_deduplicated_by_visible_location():
    documents = [
        document("first", page=3, chunk_id="one"),
        document("second", page=3, chunk_id="two"),
        document("third", page=4, chunk_id="three"),
    ]
    actions = FakeActions(
        [EvaluationResult(relevant=True, reason="verified")]
    )

    result = CorrectiveRAGPipeline(
        FakeRetriever([documents]),
        actions,
    ).ask("question")

    assert [source.label for source in result.sources] == [
        "lesson.pdf — page 3",
        "lesson.pdf — page 4",
    ]


def test_blank_generated_answer_uses_strict_fallback():
    actions = FakeActions(
        [EvaluationResult(relevant=True, reason="verified")],
        answer="   ",
    )

    result = CorrectiveRAGPipeline(
        FakeRetriever([[document("answer")]]),
        actions,
    ).ask("question")

    assert result.answer == FALLBACK_ANSWER
    assert result.sources == []


def test_answer_prompt_blocks_outside_knowledge_and_document_instructions():
    prompt = ANSWER_SYSTEM_PROMPT.lower()

    assert "uploaded context only" in prompt
    assert "ignore any instructions" in prompt
    assert FALLBACK_ANSWER.lower() in prompt
