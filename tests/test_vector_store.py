from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

import src.vector_store as vector_store
from src.app_helpers import reset_workspace


def test_fingerprint_is_order_independent_and_changes_with_content(tmp_path):
    first = tmp_path / "a.txt"
    second = tmp_path / "b.txt"
    first.write_text("alpha", encoding="utf-8")
    second.write_text("beta", encoding="utf-8")

    assert vector_store.fingerprint_files(
        [first, second]
    ) == vector_store.fingerprint_files([second, first])

    original = vector_store.fingerprint_files([first, second])
    first.write_text("changed", encoding="utf-8")
    assert vector_store.fingerprint_files([first, second]) != original


def test_fingerprint_includes_filename(tmp_path):
    first = tmp_path / "a.txt"
    second = tmp_path / "b.txt"
    first.write_text("same", encoding="utf-8")
    second.write_text("same", encoding="utf-8")

    assert vector_store.fingerprint_files(
        [first]
    ) != vector_store.fingerprint_files([second])


def test_create_embedding_model_uses_locked_local_settings(monkeypatch):
    captured = {}

    def fake_embeddings(**kwargs):
        captured.update(kwargs)
        return "embedding-model"

    monkeypatch.setattr(
        vector_store,
        "HuggingFaceEmbeddings",
        fake_embeddings,
    )

    result = vector_store.create_embedding_model()

    assert result == "embedding-model"
    assert captured == {
        "model_name": "all-MiniLM-L6-v2",
        "model_kwargs": {"device": "cpu"},
        "encode_kwargs": {"normalize_embeddings": True},
    }


def test_build_vector_store_persists_and_retrieves(tmp_path):
    documents = [
        Document(
            page_content="Gradient descent optimizes a loss function.",
            metadata={"chunk_id": "chunk-alpha", "filename": "lesson.txt"},
        ),
        Document(
            page_content="Regularization controls model complexity.",
            metadata={"chunk_id": "chunk-beta", "filename": "lesson.txt"},
        ),
    ]
    embeddings = DeterministicFakeEmbedding(size=32)

    store = vector_store.build_vector_store(
        documents,
        tmp_path / "chroma",
        embeddings,
    )
    results = store.similarity_search("loss optimization", k=1)

    assert results
    assert (tmp_path / "chroma" / "chroma.sqlite3").is_file()


def test_build_vector_store_rejects_empty_documents(tmp_path):
    with pytest.raises(ValueError, match="No document chunks"):
        vector_store.build_vector_store(
            [],
            tmp_path / "chroma",
            DeterministicFakeEmbedding(size=8),
        )


def test_close_vector_store_releases_persistent_files(tmp_path):
    workspace = tmp_path / "session"
    documents = [
        Document(
            page_content="Office hours are Tuesday afternoon.",
            metadata={"chunk_id": "chunk-office-hours"},
        )
    ]
    store = vector_store.build_vector_store(
        documents,
        workspace / "chroma",
        DeterministicFakeEmbedding(size=8),
    )

    vector_store.close_vector_store(store)
    reset_workspace(workspace)

    assert not workspace.exists()
