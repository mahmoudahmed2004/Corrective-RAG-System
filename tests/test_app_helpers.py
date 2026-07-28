from pathlib import Path

import pytest

import src.app_helpers as app_helpers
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


def test_secret_key_is_trimmed():
    assert resolve_api_key({"GEMINI_API_KEY": " secret "}) == "secret"


def test_missing_secret_returns_empty_string():
    assert resolve_api_key({}) == ""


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


def test_reset_retries_a_transient_windows_file_lock(
    tmp_path,
    monkeypatch,
):
    workspace = tmp_path / "session"
    workspace.mkdir()
    (workspace / "locked.sqlite3").write_text("temporary", encoding="utf-8")
    real_rmtree = app_helpers.shutil.rmtree
    attempts = []
    delays = []

    def transient_lock(target):
        attempts.append(Path(target))
        if len(attempts) == 1:
            raise PermissionError("file is temporarily locked")
        real_rmtree(target)

    monkeypatch.setattr(app_helpers.shutil, "rmtree", transient_lock)
    monkeypatch.setattr(app_helpers.time, "sleep", delays.append)

    reset_workspace(workspace)

    assert attempts == [workspace.resolve(), workspace.resolve()]
    assert delays == [0.05]
    assert not workspace.exists()
