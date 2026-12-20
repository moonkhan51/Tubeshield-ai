from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_homepage_renders_without_fake_results():
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    app = AppTest.from_file(app_path, default_timeout=10).run(timeout=10)

    assert not app.exception
    assert app.button[0].label == "Analyze Channel"
    assert any(
        "Health and policy-risk analysis is not available yet" in element.value
        for element in app.markdown
    )
