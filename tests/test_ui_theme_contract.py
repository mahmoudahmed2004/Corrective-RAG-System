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
    assert (
        'STYLE_PATH = Path(__file__).parent / "assets" / "chatgpt-theme.css"'
        in APP_TEXT
    )
    assert "def load_ui_theme() -> None:" in APP_TEXT
    assert 'STYLE_PATH.read_text(encoding="utf-8")' in APP_TEXT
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
        '[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"])',
        '[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"])',
        ".grounded-label",
        ".sidebar-brand",
        ".sidebar-label",
        "unicode-bidi: plaintext",
        "@media (max-width: 768px)",
        "@media (prefers-reduced-motion: reduce)",
    ):
        assert marker in css
