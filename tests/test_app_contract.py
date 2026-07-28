import ast
from pathlib import Path

from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def test_initial_streamlit_screen_is_ready_and_safe():
    app = AppTest.from_file(str(APP_PATH)).run(timeout=30)

    assert not app.exception
    assert app.title[0].value == "Corrective Course Q&A"
    labels = {button.label for button in app.button}
    assert "Process documents" in labels
    assert "Reset knowledge base" in labels
    assert "Clear chat" in labels
    assert app.chat_input[0].disabled


def test_answer_is_rendered_outside_collapsed_status_container():
    tree = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    status_blocks = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.With)
        and any(
            isinstance(item.context_expr, ast.Call)
            and isinstance(item.context_expr.func, ast.Attribute)
            and item.context_expr.func.attr == "status"
            for item in node.items
        )
    ]

    assert status_blocks
    for status_block in status_blocks:
        nested_calls = [
            node
            for node in ast.walk(status_block)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "render_assistant_result"
        ]
        assert not nested_calls


def test_gemini_key_is_secret_only():
    source = APP_PATH.read_text(encoding="utf-8")

    assert '"Gemini API key"' not in source
    assert "manual_key" not in source
    assert "resolve_api_key(configured_secrets())" in source
    assert "Add GEMINI_API_KEY to .streamlit/secrets.toml" in source
