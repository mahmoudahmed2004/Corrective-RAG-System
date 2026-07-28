# Streamlit UI Contrast Repair Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove the Gemini API-key field and repair the Streamlit toolbar, uploader, button, status, chat, and RTL contrast defects shown in the supplied screenshots.

**Architecture:** Keep the existing Streamlit component structure and Corrective RAG flow. Move key resolution to a secret-only helper, set a native light Streamlit theme as the baseline, and layer narrowly scoped CSS over semantic `data-testid` regions so sidebar and main-canvas controls cannot inherit conflicting theme colors.

**Tech Stack:** Python 3.11+, Streamlit 1.60, native Streamlit TOML theme configuration, scoped CSS, Pytest, Streamlit AppTest.

## Global Constraints

- Read `GEMINI_API_KEY` only from `st.secrets`; no manual key field or fallback input.
- Keep the Gemini model selector.
- Use exactly `320px` for the desktop sidebar width.
- Preserve the Retrieve → Verify → Correct → Answer rail and all Corrective RAG behavior.
- Keep the palette tokens `#F4F7FB`, `#FFFFFF`, `#172033`, `#65718A`, `#3157D5`, `#121B2F`, `#202A40`, `#0F8B8D`, and `#E5484D`.
- Preserve visible keyboard focus, `prefers-reduced-motion`, and bidirectional Arabic/English text.
- Never add or stage `.streamlit/secrets.toml`.

---

## File Structure

- Modify `src/app_helpers.py`: make API-key resolution secret-only.
- Modify `app.py`: remove the key input and add missing-secret guidance plus scoped UI styles.
- Create `.streamlit/config.toml`: establish a deterministic light theme before custom styles apply.
- Modify `tests/test_app_helpers.py`: prove manual key fallback no longer exists.
- Modify `tests/test_app_contract.py`: prove the key field is absent and secret-only calls are used.
- Create `tests/test_ui_theme_contract.py`: lock theme values and required semantic style regions.
- Modify `tests/test_readme_contract.py`: require secret-only local instructions.
- Modify `README.md`: remove the sidebar-key workflow and explain secret-only configuration.

### Task 1: Secret-Only Gemini Configuration

**Files:**
- Modify: `src/app_helpers.py:17-25`
- Modify: `app.py:8-17,374-417,452`
- Modify: `tests/test_app_helpers.py:17-28`
- Modify: `tests/test_app_contract.py`

**Interfaces:**
- Consumes: a mapping returned by `configured_secrets()`.
- Produces: `resolve_api_key(secrets: Mapping[str, Any]) -> str`; an empty string disables chat and triggers sidebar guidance.

- [ ] **Step 1: Write failing helper and application contracts**

Replace the two manual-key tests in `tests/test_app_helpers.py` with:

```python
def test_secret_key_is_trimmed():
    assert resolve_api_key({"GEMINI_API_KEY": " secret "}) == "secret"


def test_missing_secret_returns_empty_string():
    assert resolve_api_key({}) == ""
```

Add to `tests/test_app_contract.py`:

```python
def test_gemini_key_is_secret_only():
    source = APP_PATH.read_text(encoding="utf-8")
    assert '"Gemini API key"' not in source
    assert "manual_key" not in source
    assert "resolve_api_key(configured_secrets())" in source
    assert "Add GEMINI_API_KEY to .streamlit/secrets.toml" in source
```

- [ ] **Step 2: Run the contracts and confirm the old manual API still fails**

Run:

```bash
python -m pytest tests/test_app_helpers.py tests/test_app_contract.py -q
```

Expected: FAIL because `resolve_api_key` still requires `manual_key` and `app.py` still renders the password input.

- [ ] **Step 3: Implement secret-only resolution**

Change `src/app_helpers.py` to:

```python
def resolve_api_key(secrets: Mapping[str, Any]) -> str:
    """Return the configured Gemini secret without exposing a UI fallback."""

    return str(secrets.get("GEMINI_API_KEY", "")).strip()
```

In the sidebar section of `app.py`, remove `has_secret`, `manual_key`, and the
Gemini API-key `st.text_input`. Keep the model input, then add:

```python
    if not resolve_api_key(configured_secrets()):
        st.warning(
            "Add GEMINI_API_KEY to .streamlit/secrets.toml, then restart "
            "the app to enable questions."
        )
```

Resolve the key outside the sidebar with:

```python
api_key = resolve_api_key(configured_secrets())
```

Change the not-ready question warning to:

```python
st.warning(
    "Process course files and add GEMINI_API_KEY to "
    ".streamlit/secrets.toml first."
)
```

- [ ] **Step 4: Run the focused tests**

Run:

```bash
python -m pytest tests/test_app_helpers.py tests/test_app_contract.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit the secret-only behavior**

```bash
git add src/app_helpers.py app.py tests/test_app_helpers.py tests/test_app_contract.py
git commit -m "fix: make Gemini configuration secret-only"
```

### Task 2: Deterministic Theme and Scoped Contrast

**Files:**
- Create: `.streamlit/config.toml`
- Modify: `app.py:40-169`
- Create: `tests/test_ui_theme_contract.py`

**Interfaces:**
- Consumes: Streamlit's stable semantic `data-testid` regions.
- Produces: deterministic light base colors plus scoped sidebar, toolbar, uploader, button, status, message, and composer styling.

- [ ] **Step 1: Write a failing theme and style contract**

Create `tests/test_ui_theme_contract.py`:

```python
import tomllib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
APP_TEXT = (ROOT / "app.py").read_text(encoding="utf-8")
THEME_PATH = ROOT / ".streamlit" / "config.toml"


def test_native_streamlit_theme_is_locked_to_light_palette():
    theme = tomllib.loads(THEME_PATH.read_text(encoding="utf-8"))["theme"]
    assert theme == {
        "base": "light",
        "primaryColor": "#3157D5",
        "backgroundColor": "#F4F7FB",
        "secondaryBackgroundColor": "#FFFFFF",
        "textColor": "#172033",
        "font": "sans-serif",
    }


def test_css_scopes_every_reported_contrast_region():
    for marker in (
        'data-testid="stHeader"',
        'data-testid="stToolbar"',
        'data-testid="stSidebar"',
        'data-testid="stFileUploader"',
        'data-testid="stBaseButton-secondary"',
        'data-testid="stStatusWidget"',
        'data-testid="stChatMessage"',
        'data-testid="stBottom"',
        'data-testid="stChatInput"',
        "unicode-bidi: plaintext",
        "width: 320px",
    ):
        assert marker in APP_TEXT
```

- [ ] **Step 2: Run the contract and confirm missing theme/style markers**

Run:

```bash
python -m pytest tests/test_ui_theme_contract.py -q
```

Expected: FAIL because `.streamlit/config.toml` does not exist and the scoped selectors are missing.

- [ ] **Step 3: Add the native light theme**

Create `.streamlit/config.toml`:

```toml
[theme]
base = "light"
primaryColor = "#3157D5"
backgroundColor = "#F4F7FB"
secondaryBackgroundColor = "#FFFFFF"
textColor = "#172033"
font = "sans-serif"
```

- [ ] **Step 4: Replace broad inherited widget colors with scoped CSS**

Extend the existing CSS in `app.py` with these regions and values:

```css
header[data-testid="stHeader"] {
    height: 0;
    min-height: 0;
    background: transparent;
}
[data-testid="stToolbar"],
[data-testid="stDecoration"],
#MainMenu {
    display: none !important;
}
[data-testid="stMainBlockContainer"] {
    padding-top: 2rem;
    padding-bottom: 7rem;
}
[data-testid="stSidebar"] {
    width: 320px !important;
    min-width: 320px !important;
    background: #121b2f;
}
[data-testid="stSidebar"] [data-testid="stFileUploader"] {
    background: #0d1527;
    border-radius: 14px;
}
[data-testid="stSidebar"] [data-testid="stFileUploaderFile"] {
    background: #202a40;
    color: #f7f9ff;
}
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {
    background: #e5484d;
    color: #ffffff;
}
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {
    background: #202a40;
    color: #ffffff;
    border-color: #46516a;
}
[data-testid="stMainBlockContainer"] [data-testid="stBaseButton-secondary"] {
    min-height: 3rem;
    background: #ffffff;
    color: #172033;
    border: 1px solid #cbd5e6;
}
[data-testid="stMainBlockContainer"] [data-testid="stBaseButton-secondary"]:hover {
    color: #2447bd;
    border-color: #3157d5;
    background: #f7f9ff;
}
[data-testid="stStatusWidget"] {
    background: #ffffff;
    color: #172033;
    border: 1px solid #dce3f0;
}
[data-testid="stStatusWidget"] p {
    color: #526079 !important;
}
[data-testid="stChatMessage"] {
    color: #172033;
}
[data-testid="stChatMessage"] p,
[data-testid="stChatInput"] textarea {
    unicode-bidi: plaintext;
    text-align: start;
}
[data-testid="stBottom"] {
    background: rgba(244, 247, 251, .96);
    border-top: 1px solid #dce3f0;
}
[data-testid="stChatInput"] {
    background: #ffffff;
    border: 1px solid #cbd5e6;
}
[data-testid="stChatInput"] textarea {
    color: #172033 !important;
    -webkit-text-fill-color: #172033;
}
[data-testid="stChatInput"] textarea::placeholder {
    color: #65718a !important;
    opacity: 1;
}
```

Keep the existing focus and reduced-motion rules. Add a narrow viewport media
query that restores the sidebar's overlay sizing and stacks example columns
without forcing a 320-pixel main-content subtraction.

- [ ] **Step 5: Run theme, application, and full tests**

Run:

```bash
python -m pytest tests/test_ui_theme_contract.py tests/test_app_contract.py -q
python -m pytest -q
python -m compileall -q src app.py
```

Expected: all tests pass and compilation exits zero.

- [ ] **Step 6: Commit the contrast repair**

```bash
git add .streamlit/config.toml app.py tests/test_ui_theme_contract.py
git commit -m "fix: repair Streamlit widget contrast"
```

### Task 3: Documentation and Live Visual Verification

**Files:**
- Modify: `README.md:105-145`
- Modify: `tests/test_readme_contract.py`

**Interfaces:**
- Consumes: secret-only configuration and the repaired live application.
- Produces: accurate local setup instructions and visual evidence that the reported screenshots no longer reproduce.

- [ ] **Step 1: Write a failing README contract**

Add to `tests/test_readme_contract.py`:

```python
def test_readme_documents_secret_only_configuration():
    text = README.read_text(encoding="utf-8")
    assert "The app does not accept API keys through the interface." in text
    assert "password field in the application sidebar" not in text
```

- [ ] **Step 2: Run the README contract**

Run:

```bash
python -m pytest tests/test_readme_contract.py -q
```

Expected: FAIL because the README still documents the removed password field.

- [ ] **Step 3: Update the local key instructions**

Replace the local Gemini-key paragraph in `README.md` with:

````markdown
Create a Gemini API key in
[Google AI Studio](https://aistudio.google.com/app/apikey), copy
`.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`, and set:

```toml
GEMINI_API_KEY = "your-real-key"
```

The app does not accept API keys through the interface. Restart Streamlit after
creating or changing the secret file. The real `secrets.toml` is ignored by Git.
````

- [ ] **Step 4: Run fresh automated verification**

Run:

```bash
python -m pytest -q
python -m compileall -q src app.py
python -m pip check
git diff --check
git check-ignore -v .streamlit/secrets.toml
```

Expected: all tests pass, no dependency or whitespace errors appear, and Git
reports `.streamlit/secrets.toml` as ignored.

- [ ] **Step 5: Run the live desktop smoke test**

Restart Streamlit so `.streamlit/config.toml` is loaded, open
`http://localhost:8501`, upload:

```text
demo_data/course_overview.txt
demo_data/course_faq.csv
```

Click **Process documents**, ask:

```text
When are the course office hours?
```

Then ask:

```text
ما هي مواعيد الساعات المكتبية؟
```

Expected: 2 files and 11 chunks, no API-key field or Deploy toolbar, readable
file rows/buttons/status/composer, an answer with sources, and correct
Arabic/English direction.

- [ ] **Step 6: Commit documentation and publish**

```bash
git add README.md tests/test_readme_contract.py
git commit -m "docs: explain secret-only local setup"
git push origin main
```
