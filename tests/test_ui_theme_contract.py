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
        'data-testid="stFileUploaderDropzone"',
        'data-testid="stFileUploaderFileName"',
        'data-testid="stFileChip"',
        'data-testid="stFileChipName"',
        'data-testid="stBaseButton-secondary"',
        'data-testid="stStatusWidget"',
        'data-testid="stChatMessage"',
        'data-testid="stBottom"',
        'data-testid="stChatInput"',
        "unicode-bidi: plaintext",
        "width: 320px",
    ):
        assert marker in APP_TEXT
