"""File fingerprinting, local embeddings, and ChromaDB construction."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Sequence

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

from src.config import EMBEDDING_MODEL


def fingerprint_files(paths: Sequence[Path]) -> str:
    """Return a stable digest over uploaded filenames and bytes."""

    digest = hashlib.sha256()
    ordered_paths = sorted(
        (Path(path) for path in paths),
        key=lambda path: (path.name.lower(), str(path.resolve()).lower()),
    )
    for path in ordered_paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def create_embedding_model() -> HuggingFaceEmbeddings:
    """Create the free local embedding model with cosine-ready vectors."""

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def build_vector_store(
    documents: Sequence[Document],
    persist_directory: Path,
    embeddings: Embeddings,
) -> Chroma:
    """Embed chunks into a session-isolated persistent Chroma collection."""

    chunks = list(documents)
    if not chunks:
        raise ValueError("No document chunks were provided.")

    directory = Path(persist_directory)
    directory.mkdir(parents=True, exist_ok=True)
    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name="course_materials",
        persist_directory=str(directory),
        ids=[str(chunk.metadata["chunk_id"]) for chunk in chunks],
        collection_metadata={"hnsw:space": "cosine"},
    )


def close_vector_store(vector_store: Chroma | None) -> None:
    """Release Chroma's persistent client and its open database files."""

    if vector_store is None:
        return
    client = getattr(vector_store, "_client", None)
    close = getattr(client, "close", None)
    if callable(close):
        close()
