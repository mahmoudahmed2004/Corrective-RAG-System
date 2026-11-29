from pathlib import Path


README = Path(__file__).resolve().parents[1] / "README.md"


def test_readme_documents_required_workflows():
    text = README.read_text(encoding="utf-8")

    for heading in (
        "# Corrective Course Q&A RAG System",
        "## How Corrective RAG Works",
        "## Supported Files",
        "## Run Locally",
        "## Run on Google Colab",
        "## Deploy on Streamlit Community Cloud",
        "## Testing",
        "## Security and Privacy",
    ):
        assert heading in text

    for required_detail in (
        "I don't know based on the uploaded materials.",
        "all-MiniLM-L6-v2",
        "Gemini",
        "source",
        "no OCR",
        "free-tier",
    ):
        assert required_detail in text


def test_readme_documents_secret_only_local_setup():
    text = README.read_text(encoding="utf-8")

    assert "copy `.streamlit/secrets.toml.example`" in text
    assert "restart Streamlit after changing the secret" in text
    assert "password field" not in text
    assert "enter or load the API key" not in text
    assert "or a password input" not in text


def test_readme_describes_the_focused_chat_interface():
    text = README.read_text(encoding="utf-8")

    assert "focused ChatGPT-style conversation" in text
    assert "inline source cards" in text
    assert "expandable corrective pipeline trace" in text
