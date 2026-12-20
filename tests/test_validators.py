import pytest

from modules.validators import normalize_channel_input


@pytest.mark.parametrize(
    ("reference", "expected"),
    [
        ("https://www.youtube.com/@TubeCreator", "@TubeCreator"),
        ("@TubeCreator", "@TubeCreator"),
        ("TubeCreator", "@TubeCreator"),
        ("UCabcdefghijklmnopqrstuv", "UCabcdefghijklmnopqrstuv"),
        (
            "https://youtube.com/channel/UCabcdefghijklmnopqrstuv",
            "UCabcdefghijklmnopqrstuv",
        ),
        ("https://youtube.com/c/ExampleChannel", "ExampleChannel"),
    ],
)
def test_normalize_supported_references(reference, expected):
    assert normalize_channel_input(reference) == expected


@pytest.mark.parametrize(
    "reference",
    [
        "",
        "https://example.com/@TubeCreator",
        "not a valid channel",
        "https://www.youtube.com/",
    ],
)
def test_reject_invalid_references(reference):
    assert normalize_channel_input(reference) == ""
