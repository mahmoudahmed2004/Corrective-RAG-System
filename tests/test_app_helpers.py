from pathlib import Path

import pytest

from src.app_helpers import (
    new_session_workspace,
    reset_workspace,
    resolve_api_key,
    save_uploaded_files,
)


class FakeUpload:
    def __init__(self, name: str, value: bytes):
        self.name = name
        self._value = value

    def getvalue(self) -> bytes:
        return self._value


def test_secret_wins_over_manual_key():
    assert (
        resolve_api_key({"GEMINI_API_KEY": " secret "}, "manual")
        == "secret"
    )


def test_manual_key_is_used_when_secret_is_missing():
    assert resolve_api_key({}, " manual ") == "manual"


def test_uploaded_names_are_sanitized(tmp_path):
    saved = save_uploaded_files(
        [FakeUpload("../../notes.txt", b"safe")],
        tmp_path,
    )

    assert saved == [tmp_path / "notes.txt"]
    assert saved[0].read_bytes() == b"safe"


def test_unsupported_upload_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="Unsupported file type"):
        save_uploaded_files(
            [FakeUpload("script.exe", b"unsafe")],
            tmp_path,
        )


def test_duplicate_upload_names_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="Duplicate filename"):
        save_uploaded_files(
            [
                FakeUpload("notes.txt", b"first"),
                FakeUpload("notes.txt", b"second"),
            ],
            tmp_path,
        )


def test_new_workspace_is_created_inside_requested_base(tmp_path):
    workspace = new_session_workspace(tmp_path)

    assert workspace.is_dir()
    assert workspace.parent == tmp_path
    assert workspace.name.startswith("corrective-rag-")


def test_reset_removes_only_the_session_workspace(tmp_path):
    workspace = tmp_path / "session"
    other = tmp_path / "other"
    workspace.mkdir()
    other.mkdir()
    (workspace / "upload.txt").write_text("temporary", encoding="utf-8")

    reset_workspace(workspace)

    assert not workspace.exists()
    assert other.exists()
