from pathlib import Path

import pytest
from docx import Document as DocxDocument
from reportlab.pdfgen import canvas

from src.ingestion import load_documents, split_documents


@pytest.fixture
def sample_files(tmp_path: Path) -> list[Path]:
    pdf_path = tmp_path / "lesson.pdf"
    pdf = canvas.Canvas(str(pdf_path))
    pdf.drawString(72, 720, "Gradient descent minimizes a loss function.")
    pdf.save()

    docx_path = tmp_path / "notes.docx"
    docx = DocxDocument()
    docx.add_paragraph("Supervised learning uses labeled examples.")
    docx.add_paragraph("Validation data helps select model settings.")
    docx.save(docx_path)

    txt_path = tmp_path / "overview.txt"
    txt_path.write_text(
        "Machine learning finds useful patterns in data.",
        encoding="utf-8",
    )

    csv_path = tmp_path / "faq.csv"
    csv_path.write_text(
        "question,answer\n"
        "What is overfitting?,Memorizing training noise.\n"
        "What is regularization?,A control on model complexity.\n",
        encoding="utf-8",
    )
    return [pdf_path, docx_path, txt_path, csv_path]


def test_loads_all_formats_and_preserves_locations(sample_files):
    result = load_documents(sample_files)

    assert result.files_processed == 4
    assert not result.issues
    assert {doc.metadata["file_type"] for doc in result.documents} == {
        "pdf",
        "docx",
        "txt",
        "csv",
    }
    assert any(doc.metadata.get("page") == 1 for doc in result.documents)
    assert any(
        doc.metadata.get("paragraph") == 1 for doc in result.documents
    )
    assert any(doc.metadata.get("row") == 1 for doc in result.documents)
    assert all(doc.metadata["source"] == doc.metadata["filename"] for doc in result.documents)


def test_split_documents_adds_stable_chunk_ids(sample_files):
    documents = load_documents(sample_files).documents
    first = split_documents(documents)
    second = split_documents(documents)

    assert first
    assert all(chunk.page_content.strip() for chunk in first)
    assert all(chunk.metadata["chunk_id"] for chunk in first)
    assert [chunk.metadata["chunk_id"] for chunk in first] == [
        chunk.metadata["chunk_id"] for chunk in second
    ]
    assert len({chunk.metadata["chunk_id"] for chunk in first}) == len(first)


def test_one_bad_file_does_not_block_valid_files(tmp_path):
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"this is not a PDF")
    valid = tmp_path / "valid.txt"
    valid.write_text("A valid lesson.", encoding="utf-8")

    result = load_documents([broken, valid])

    assert result.files_processed == 1
    assert [issue.filename for issue in result.issues] == ["broken.pdf"]
    assert [doc.metadata["filename"] for doc in result.documents] == [
        "valid.txt"
    ]


@pytest.mark.parametrize(
    ("filename", "content"),
    [
        ("empty.txt", b"   \n"),
        ("unsupported.md", b"# Lesson"),
    ],
)
def test_empty_and_unsupported_files_are_reported(tmp_path, filename, content):
    path = tmp_path / filename
    path.write_bytes(content)

    result = load_documents([path])

    assert result.files_processed == 0
    assert not result.documents
    assert len(result.issues) == 1
    assert result.issues[0].filename == filename


def test_long_text_is_split_with_metadata_preserved(tmp_path):
    path = tmp_path / "long.txt"
    path.write_text(" ".join(["learning"] * 400), encoding="utf-8")
    documents = load_documents([path]).documents

    chunks = split_documents(documents)

    assert len(chunks) > 1
    assert all(chunk.metadata["filename"] == "long.txt" for chunk in chunks)
