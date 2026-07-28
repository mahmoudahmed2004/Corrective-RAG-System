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
