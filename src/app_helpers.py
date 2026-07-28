"""Small testable helpers used by the Streamlit application."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from src.config import SUPPORTED_EXTENSIONS


class UploadedFile(Protocol):
    name: str

    def getvalue(self) -> bytes:
        """Return the uploaded bytes."""


def resolve_api_key(
    secrets: Mapping[str, Any],
    manual_key: str,
) -> str:
    """Prefer a configured Streamlit secret over a manually entered key."""

    secret_key = str(secrets.get("GEMINI_API_KEY", "")).strip()
    return secret_key or manual_key.strip()


def save_uploaded_files(
    uploads: Sequence[UploadedFile],
    directory: Path,
) -> list[Path]:
    """Save sanitized supported uploads into one session directory."""

    destination = Path(directory)
    destination.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    seen_names: set[str] = set()

    for upload in uploads:
        filename = Path(upload.name).name
        normalized_name = filename.casefold()
        if Path(filename).suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {filename}")
        if normalized_name in seen_names:
            raise ValueError(f"Duplicate filename: {filename}")
        value = upload.getvalue()
        if not value:
            raise ValueError(f"Uploaded file is empty: {filename}")
        seen_names.add(normalized_name)
        target = destination / filename
        target.write_bytes(value)
        paths.append(target)

    return paths


def new_session_workspace(base_directory: Path | None = None) -> Path:
    """Create a uniquely named temporary workspace for one user session."""

    base = str(base_directory) if base_directory is not None else None
    return Path(tempfile.mkdtemp(prefix="corrective-rag-", dir=base))


def reset_workspace(workspace: Path) -> None:
    """Remove exactly one resolved session workspace if it exists."""

    target = Path(workspace).resolve()
    if target == target.parent:
        raise ValueError("Refusing to remove a filesystem root.")
    if target.exists():
        shutil.rmtree(target)
