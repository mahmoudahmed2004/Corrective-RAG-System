"""Load supported course files and split them into attributable chunks."""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from docx import Document as DocxDocument
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from src.config import CHUNK_OVERLAP, CHUNK_SIZE, SUPPORTED_EXTENSIONS


@dataclass(frozen=True)
class IngestionIssue:
    """A non-fatal problem with one uploaded file."""

    filename: str
    message: str


@dataclass
class IngestionResult:
    """Documents and warnings produced by a batch ingestion."""

    documents: list[Document]
    issues: list[IngestionIssue]
    files_processed: int


def _normalize_text(text: str) -> str:
    return " ".join(text.split())


def _metadata(path: Path, **location: int) -> dict[str, str | int]:
    return {
        "source": path.name,
        "filename": path.name,
        "file_type": path.suffix.lower().lstrip("."),
        **location,
    }


def _load_pdf(path: Path) -> list[Document]:
    documents: list[Document] = []
    reader = PdfReader(path)
    for index, page in enumerate(reader.pages, start=1):
        text = _normalize_text(page.extract_text() or "")
        if text:
            documents.append(
                Document(
                    page_content=text,
                    metadata=_metadata(path, page=index),
                )
            )
    return documents


def _load_docx(path: Path) -> list[Document]:
    source = DocxDocument(path)
    return [
        Document(
            page_content=text,
            metadata=_metadata(path, paragraph=index),
        )
        for index, paragraph in enumerate(source.paragraphs, start=1)
        if (text := _normalize_text(paragraph.text))
    ]


def _load_txt(path: Path) -> list[Document]:
    text = _normalize_text(path.read_text(encoding="utf-8-sig"))
    return (
        [Document(page_content=text, metadata=_metadata(path))]
        if text
        else []
    )


def _load_csv(path: Path) -> list[Document]:
    documents: list[Document] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            return documents
        for index, row in enumerate(reader, start=1):
            fields = [
                f"{key.strip()}: {_normalize_text(value or '')}"
                for key, value in row.items()
                if key and _normalize_text(value or "")
            ]
            if fields:
                documents.append(
                    Document(
                        page_content=" | ".join(fields),
                        metadata=_metadata(path, row=index),
                    )
                )
    return documents


_LOADERS: dict[str, Callable[[Path], list[Document]]] = {
    ".pdf": _load_pdf,
    ".docx": _load_docx,
    ".txt": _load_txt,
    ".csv": _load_csv,
}


def _load_one(path: Path) -> list[Document]:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {suffix or 'none'}")
    if not path.is_file():
        raise ValueError("File does not exist.")
    documents = _LOADERS[suffix](path)
    if not documents:
        raise ValueError("No usable text was found.")
    return documents


def load_documents(paths: Sequence[Path]) -> IngestionResult:
    """Load valid files while reporting file-specific failures."""

    documents: list[Document] = []
    issues: list[IngestionIssue] = []
    files_processed = 0

    for input_path in paths:
        path = Path(input_path)
        try:
            loaded = _load_one(path)
        except (OSError, ValueError, UnicodeError, PdfReadError) as exc:
            issues.append(IngestionIssue(path.name, str(exc)))
            continue
        documents.extend(loaded)
        files_processed += 1

    return IngestionResult(documents, issues, files_processed)


def split_documents(documents: Sequence[Document]) -> list[Document]:
    """Create deterministic overlapping chunks with stable identifiers."""

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = [
        chunk
        for chunk in splitter.split_documents(list(documents))
        if chunk.page_content.strip()
    ]
    for index, chunk in enumerate(chunks):
        identity = "|".join(
            (
                str(chunk.metadata.get("filename", "")),
                str(chunk.metadata.get("page", "")),
                str(chunk.metadata.get("row", "")),
                str(chunk.metadata.get("paragraph", "")),
                str(index),
                chunk.page_content,
            )
        )
        chunk.metadata["chunk_id"] = hashlib.sha256(
            identity.encode("utf-8")
        ).hexdigest()[:16]
    return chunks
