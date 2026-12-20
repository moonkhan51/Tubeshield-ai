from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_homepage_renders_foundation_ui():
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    app = AppTest.from_file(app_path).run()

    assert not app.exception
    assert any("TubeShield AI" in text.value for text in app.markdown)
    assert any("Analyze a YouTube channel" in text.value for text in app.subheader)
    assert app.button[0].label == "Analyze Channel"
