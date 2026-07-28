import ast
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "Corrective_RAG_Colab.ipynb"
DEMO_OVERVIEW = ROOT / "demo_data" / "course_overview.txt"
DEMO_FAQ = ROOT / "demo_data" / "course_faq.csv"


def test_notebook_contract():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))

    assert notebook["nbformat"] == 4
    assert notebook["metadata"]["colab"]["name"] == "Corrective_RAG_Colab.ipynb"

    text = "\n".join(
        "".join(cell.get("source", [])) for cell in notebook["cells"]
    )
    required_tokens = (
        "Corrective RAG",
        "requirements.txt",
        "GEMINI_API_KEY",
        "userdata.get",
        "getpass",
        "streamlit run app.py",
        "cloudflared",
        "pytest",
        "cleanup",
    )
    for token in required_tokens:
        assert token in text

    forbidden_tokens = (
        "replace-with-your-key",
        "AIzaSy",
        "GEMINI_API_KEY = \"",
        "GEMINI_API_KEY = '",
    )
    for token in forbidden_tokens:
        assert token not in text


def test_python_notebook_cells_compile():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))

    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell.get("source", []))
        if source.lstrip().startswith(("%", "!")):
            continue
        ast.parse(source, filename=f"notebook-cell-{cell['id']}")


def test_demo_course_is_present_and_useful():
    overview = DEMO_OVERVIEW.read_text(encoding="utf-8")
    assert "Data Science Foundations" in overview
    assert len(overview.split()) >= 100

    with DEMO_FAQ.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) >= 6
    assert set(rows[0]) == {"question", "answer", "topic"}
    assert all(row["question"].strip() and row["answer"].strip() for row in rows)
