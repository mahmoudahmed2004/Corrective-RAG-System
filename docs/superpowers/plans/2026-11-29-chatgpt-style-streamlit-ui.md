# ChatGPT-Style Streamlit UI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the current dashboard-like Streamlit interface with the approved clean ChatGPT-style chat experience while preserving every Corrective RAG behavior.

**Architecture:** Keep the application and session orchestration in `app.py`, but move the large visual stylesheet into `assets/chatgpt-theme.css` so the UI contract can be tested independently. Add small rendering helpers in `app.py` for the top bar and welcome state, reuse Streamlit chat messages and input for accessibility, and keep sources plus pipeline trace attached to each assistant answer.

**Tech Stack:** Python 3.11, Streamlit, HTML/CSS, pytest, Streamlit AppTest, existing LangChain/Gemini/Hugging Face/ChromaDB pipeline.

## Global Constraints

- Preserve document extraction, chunking, embeddings, ChromaDB, Gemini prompts, corrective evaluation, one-rewrite limit, attribution, and workspace security.
- Keep Gemini configuration secret-only through `.streamlit/secrets.toml`.
- Use the approved near-black `#171717`, light neutral main surface, and green `#10A37F` accent.
- Keep the sidebar collapsible and preserve its collapse control while hiding Streamlit deployment chrome.
- Support English, Arabic, long filenames, mobile widths, and reduced-motion preferences.
- Preserve unrelated working-tree changes in `demo_data/`, `data/`, and `.superpowers/`; stage only files named by each task.
- Do not add a frontend framework or new runtime dependency.

---

## File Structure

- Create `assets/chatgpt-theme.css`: all scoped Streamlit selectors, visual tokens, responsive rules, bidi handling, and component styling.
- Modify `.streamlit/config.toml`: native light theme aligned with the new green-accent visual system.
- Modify `app.py`: load the stylesheet, render the minimal top bar, restructure the sidebar, render the welcome state, and keep the chat flow unchanged.
- Modify `tests/test_ui_theme_contract.py`: verify the native theme and required CSS selectors/tokens.
- Modify `tests/test_app_contract.py`: verify the new shell, controls, secret-only setup, and the existing status/answer separation.
- Modify `README.md`: describe the simplified chat experience after live verification.

---

### Task 1: Extract and Lock the ChatGPT-Style Theme

**Files:**
- Create: `assets/chatgpt-theme.css`
- Modify: `.streamlit/config.toml`
- Modify: `app.py:31-369`
- Test: `tests/test_ui_theme_contract.py`

**Interfaces:**
- Consumes: Streamlit test IDs already emitted by the installed Streamlit version.
- Produces: `STYLE_PATH: Path` and `load_ui_theme() -> None` in `app.py`; CSS class names `app-topbar`, `assistant-mark`, `welcome-state`, `source-card`, and `source-index` for Task 2.

- [ ] **Step 1: Replace the theme contract with failing tests**

```python
import tomllib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
APP_TEXT = (ROOT / "app.py").read_text(encoding="utf-8")
CSS_PATH = ROOT / "assets" / "chatgpt-theme.css"
THEME_PATH = ROOT / ".streamlit" / "config.toml"


def test_native_streamlit_theme_matches_chat_palette():
    theme = tomllib.loads(THEME_PATH.read_text(encoding="utf-8"))["theme"]
    assert theme == {
        "base": "light",
        "primaryColor": "#10A37F",
        "backgroundColor": "#FFFFFF",
        "secondaryBackgroundColor": "#F7F7F8",
        "textColor": "#202123",
        "font": "sans-serif",
    }


def test_chat_theme_is_external_and_loaded_by_the_app():
    assert 'STYLE_PATH = Path(__file__).parent / "assets" / "chatgpt-theme.css"' in APP_TEXT
    assert "def load_ui_theme() -> None:" in APP_TEXT
    assert "STYLE_PATH.read_text(encoding=\"utf-8\")" in APP_TEXT
    assert CSS_PATH.is_file()


def test_chat_theme_covers_required_components():
    css = CSS_PATH.read_text(encoding="utf-8")
    for marker in (
        "--chat-green: #10a37f",
        'data-testid="stSidebar"',
        'data-testid="stSidebarCollapseButton"',
        'data-testid="stFileUploaderDropzone"',
        'data-testid="stFileChip"',
        'data-testid="stChatMessage"',
        'data-testid="stStatusWidget"',
        'data-testid="stBottom"',
        'data-testid="stChatInput"',
        ".app-topbar",
        ".welcome-state",
        ".source-card",
        "unicode-bidi: plaintext",
        "@media (max-width: 768px)",
        "@media (prefers-reduced-motion: reduce)",
    ):
        assert marker in css
```

- [ ] **Step 2: Run the theme tests and confirm the red state**

Run: `python -m pytest tests/test_ui_theme_contract.py -q`

Expected: failures because `assets/chatgpt-theme.css`, `STYLE_PATH`, and the green native theme do not exist yet.

- [ ] **Step 3: Add the external theme and minimal loader**

Add this loader near the top of `app.py` and replace the existing inline `<style>` block:

```python
STYLE_PATH = Path(__file__).parent / "assets" / "chatgpt-theme.css"


def load_ui_theme() -> None:
    css = STYLE_PATH.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


load_ui_theme()
```

Set `.streamlit/config.toml` to:

```toml
[theme]
base = "light"
primaryColor = "#10A37F"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F7F7F8"
textColor = "#202123"
font = "sans-serif"
```

Create `assets/chatgpt-theme.css` with these required foundations and carry over the verified uploader/status contrast selectors from the old inline CSS:

```css
:root {
  --chat-ink: #202123;
  --chat-muted: #6e6e80;
  --chat-green: #10a37f;
  --chat-sidebar: #171717;
  --chat-sidebar-hover: #2f2f2f;
  --chat-surface: #ffffff;
  --chat-soft: #f7f7f8;
  --chat-line: #e5e5e5;
}

.stApp { background: var(--chat-surface); color: var(--chat-ink); }
header[data-testid="stHeader"] { height: 0; min-height: 0; background: transparent; }
[data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu { display: none !important; }
[data-testid="stMainBlockContainer"] { max-width: 860px; padding: 1.25rem 1.5rem 8rem; }
[data-testid="stSidebar"] { width: 280px !important; min-width: 280px !important; background: var(--chat-sidebar); }
[data-testid="stSidebarCollapseButton"], [data-testid="stSidebarCollapsedControl"] { display: flex !important; }
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] { unicode-bidi: plaintext; text-align: start; }
[data-testid="stBottom"] { background: rgba(255,255,255,.96); border-top: 0; }
[data-testid="stChatInput"] { border: 1px solid #d9d9e3; border-radius: 24px; box-shadow: 0 3px 14px rgba(0,0,0,.08); }
[data-testid="stChatInput"] textarea { unicode-bidi: plaintext; text-align: start; }
@media (max-width: 768px) { [data-testid="stMainBlockContainer"] { padding: 1rem 1rem 7rem; } }
@media (prefers-reduced-motion: reduce) { * { transition: none !important; scroll-behavior: auto !important; } }
```

- [ ] **Step 4: Run focused tests and compile the app**

Run: `python -m pytest tests/test_ui_theme_contract.py -q && python -m py_compile app.py`

Expected: all theme tests pass and compilation exits with code 0.

- [ ] **Step 5: Commit the isolated theme change**

```bash
git add assets/chatgpt-theme.css .streamlit/config.toml app.py tests/test_ui_theme_contract.py
git commit -m "style: add ChatGPT-inspired Streamlit theme"
```

---

### Task 2: Build the Minimal Chat Shell and Welcome State

**Files:**
- Modify: `app.py:531-626`
- Modify: `assets/chatgpt-theme.css`
- Test: `tests/test_app_contract.py`

**Interfaces:**
- Consumes: `load_ui_theme()`, existing `process_uploads()`, `clear_knowledge_state()`, `configured_secrets()`, `EXAMPLE_QUESTIONS`, and session-state keys.
- Produces: `render_topbar() -> None`, `render_welcome_state() -> None`, a **New chat** control, and the approved visible copy.

- [ ] **Step 1: Add failing application-shell contracts**

Keep the existing status AST and secret-only tests, update the initial AppTest expectations, and add this source contract:

```python
def test_initial_streamlit_screen_is_ready_and_safe():
    app = AppTest.from_file(str(APP_PATH)).run(timeout=30)
    assert not app.exception
    labels = {button.label for button in app.button}
    assert "New chat" in labels
    assert "Process documents" in labels
    assert "Reset knowledge base" in labels
    assert app.chat_input[0].disabled


def test_chatgpt_style_shell_replaces_dashboard_shell():
    source = APP_PATH.read_text(encoding="utf-8")
    for required in (
        "def render_topbar() -> None:",
        "def render_welcome_state() -> None:",
        'class="app-topbar"',
        'class="welcome-state"',
        "How can I help with your course?",
        "Ask anything from your uploaded materials",
        'st.button("New chat"',
    ):
        assert required in source
    assert "hero-panel" not in source
    assert 'st.title("Corrective Course Q&A")' not in source
    assert 'st.text_input(\n        "Gemini model"' not in source
```

- [ ] **Step 2: Run the application contract and confirm it fails**

Run: `python -m pytest tests/test_app_contract.py -q`

Expected: failure because the current hero, title, model input, and sidebar controls still exist.

- [ ] **Step 3: Add top-bar and welcome rendering helpers**

Add these helpers above `initialize_state()`:

```python
def render_topbar() -> None:
    st.markdown(
        """
        <div class="app-topbar">
          <div class="assistant-identity">
            <span class="assistant-mark" aria-hidden="true">C</span>
            <span>Course AI</span>
          </div>
          <span class="grounded-label">Grounded in your files</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_welcome_state() -> None:
    st.markdown(
        """
        <section class="welcome-state">
          <div class="welcome-mark" aria-hidden="true">C</div>
          <h1>How can I help with your course?</h1>
          <p>Ask anything from your uploaded materials.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )
```

Remove the old hero and `st.title()` block. Call `render_topbar()` on every run, and call `render_welcome_state()` only when `st.session_state.messages` is empty.

- [ ] **Step 4: Restructure the sidebar without changing behavior**

Use the environment model without showing a field:

```python
model_name = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip()

with st.sidebar:
    st.markdown(
        '<div class="sidebar-brand"><span class="assistant-mark">C</span>'
        '<strong>Course AI</strong></div>',
        unsafe_allow_html=True,
    )
    if st.button("New chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.markdown('<div class="sidebar-label">COURSE FILES</div>', unsafe_allow_html=True)
    uploads = st.file_uploader(
        "Upload course files",
        type=["pdf", "docx", "txt", "csv"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )
```

Keep the secret warning, process action, file/chunk metrics, reset action, and clear action. Use the existing handlers exactly; only labels and placement may change.

- [ ] **Step 5: Keep example prompts inside the empty state flow**

Render the three existing `EXAMPLE_QUESTIONS` only when no chat messages exist. Keep the same button behavior:

```python
if not st.session_state.messages:
    render_welcome_state()
    example_columns = st.columns(len(EXAMPLE_QUESTIONS))
    for column, example in zip(example_columns, EXAMPLE_QUESTIONS):
        if column.button(example, use_container_width=True):
            st.session_state.pending_question = example
```

- [ ] **Step 6: Run shell tests and the complete test suite**

Run: `python -m pytest tests/test_app_contract.py tests/test_ui_theme_contract.py -q`

Expected: focused UI tests pass.

Run: `python -m pytest -q`

Expected: the full suite passes with no RAG behavior regression.

- [ ] **Step 7: Commit the shell change**

```bash
git add app.py assets/chatgpt-theme.css tests/test_app_contract.py
git commit -m "feat: redesign Streamlit as a focused chat"
```

---

### Task 3: Polish Messages, Sources, States, and Responsive Behavior

**Files:**
- Modify: `app.py:485-528, 614-678`
- Modify: `assets/chatgpt-theme.css`
- Modify: `README.md`
- Test: `tests/test_app_contract.py`
- Test: `tests/test_ui_theme_contract.py`

**Interfaces:**
- Consumes: `PipelineResult`, existing `render_trace()`, Streamlit `st.chat_message()`, and the CSS classes from Task 1.
- Produces: readable user and assistant message states, compact source cards, collapsed trace, inline errors, and final documentation copy.

- [ ] **Step 1: Add failing contracts for answer presentation**

Add these assertions to the static shell contract:

```python
def test_answer_ui_keeps_sources_and_corrective_trace():
    source = APP_PATH.read_text(encoding="utf-8")
    assert 'class="source-card"' in source
    assert 'class="source-index"' in source
    assert 'st.expander("Pipeline details", expanded=False)' in source
    assert 'label="Corrective retrieval complete"' in source
    assert "render_assistant_result(result)" in source
```

Extend the CSS marker test with:

```python
for marker in (
    '[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"])',
    '[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"])',
    ".grounded-label",
    ".sidebar-brand",
    ".sidebar-label",
):
    assert marker in css
```

- [ ] **Step 2: Run focused tests and confirm the new style contract fails**

Run: `python -m pytest tests/test_app_contract.py tests/test_ui_theme_contract.py -q`

Expected: failure because user/assistant message distinction and new shell selectors are not complete.

- [ ] **Step 3: Add message and source styling without changing answer data**

Add scoped rules that create a subtle user bubble and an open assistant answer:

```css
[data-testid="stChatMessage"] { max-width: 760px; margin-inline: auto; background: transparent; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  width: fit-content;
  max-width: min(75%, 620px);
  margin-inline-start: auto;
  margin-inline-end: 0;
  background: var(--chat-soft);
  border-radius: 18px;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
  margin-inline: auto;
  padding-inline: 0;
}
.source-card {
  display: inline-flex;
  gap: .45rem;
  margin: .3rem .35rem .3rem 0;
  padding: .55rem .7rem;
  border: 1px solid #dce9e5;
  border-radius: 10px;
  background: #f2f7f5;
}
.source-index { color: #087b5d; font-size: .72rem; font-weight: 700; }
```

Keep `render_sources()`, `render_trace()`, and `render_assistant_result()` data flow unchanged. Escape source labels with `html.escape(source.label)` before inserting them into unsafe HTML and import `html` at the top of `app.py`.

- [ ] **Step 4: Polish disabled, loading, error, and mobile states**

Ensure CSS covers:

```css
[data-testid="stStatusWidget"] { border: 1px solid var(--chat-line); border-radius: 12px; background: #fff; }
[data-testid="stAlert"] { border-radius: 12px; }
[data-testid="stChatInput"] textarea:disabled { cursor: not-allowed; }
[data-testid="stFileChipName"] { white-space: normal !important; overflow-wrap: anywhere; }
@media (max-width: 768px) {
  [data-testid="stSidebar"] { width: min(280px, 88vw) !important; min-width: min(280px, 88vw) !important; }
  .welcome-state { min-height: 38vh; }
  [data-testid="stMainBlockContainer"] [data-testid="stHorizontalBlock"] { flex-direction: column; }
}
```

Do not expose raw secret values. Keep API errors readable and leave prior messages plus the knowledge base intact.

- [ ] **Step 5: Update the README interface description**

Replace the current UI sentence with:

```markdown
The Streamlit interface uses a focused ChatGPT-style conversation, a compact
course-file sidebar, example prompts, inline source cards, and an expandable
corrective pipeline trace.
```

Do not change setup commands, model names, security guidance, or architecture documentation.

- [ ] **Step 6: Run all automated verification**

Run: `python -m pytest -q`

Expected: every test passes.

Run: `python -m py_compile app.py` and compile every `src/*.py` file.

Expected: all commands exit with code 0.

Run: `git diff --check`

Expected: no whitespace errors.

- [ ] **Step 7: Perform live browser verification**

Start the app on port 8501, upload the user's current `data/course_faq.csv` and
`data/course_overview.txt`, and verify:

1. the welcome state and example cards are centered and readable;
2. the sidebar is collapsible and its file rows remain dark with light text;
3. processing produces two indexed files and eleven chunks;
4. `When are office hours?` produces an answer with source cards;
5. `ما هي مواعيد الساعات المكتبية؟` is displayed with correct start alignment and readable mixed-direction text;
6. pipeline details are collapsed after completion and open correctly;
7. the user bubble, assistant answer, composer, loading status, and mobile-width layout have sufficient contrast;
8. the Gemini API key field is absent.

Leave the final application running at `http://localhost:8501`.

- [ ] **Step 8: Commit the final polish and documentation**

```bash
git add app.py assets/chatgpt-theme.css README.md tests/test_app_contract.py tests/test_ui_theme_contract.py
git commit -m "polish: complete ChatGPT-style RAG experience"
```

- [ ] **Step 9: Push the verified main branch**

Run: `git status --short` and confirm that only the user's pre-existing unrelated changes remain.

Run: `git push origin main`

Expected: GitHub reports that `main` was updated successfully.
