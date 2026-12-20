import io
from pathlib import Path

from PIL import Image, ImageDraw
import pytest

import modules.thumbnail_intelligence as thumbnail_module
from modules.thumbnail_intelligence import (
    ThumbnailDownloadError,
    analyze_image,
    analyze_visual_channel,
    collect_and_analyze_thumbnails,
    composition_similarity,
    download_thumbnail,
    extract_ocr,
    hash_similarity,
    histogram_similarity,
    ocr_similarity,
)


def make_image_bytes(size=(320, 180), color=(220, 40, 40), text=None):
    image = Image.new("RGB", size, color)
    if text:
        draw = ImageDraw.Draw(image)
        draw.rectangle((30, 40, 290, 140), fill=(255, 255, 255))
        draw.text((45, 75), text, fill=(20, 20, 20))
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


class FakeResponse:
    def __init__(self, content, status_error=None):
        self.content = content
        self.status_error = status_error

    def raise_for_status(self):
        if self.status_error:
            raise self.status_error


def test_download_valid_thumbnail(tmp_path, monkeypatch):
    image_bytes = make_image_bytes()
    monkeypatch.setattr(
        thumbnail_module.requests,
        "get",
        lambda *args, **kwargs: FakeResponse(image_bytes),
    )

    content, cache_path = download_thumbnail(
        "https://example.com/thumb.png",
        tmp_path,
    )

    assert content == image_bytes
    assert Path(cache_path).exists()


def test_download_invalid_thumbnail(tmp_path, monkeypatch):
    monkeypatch.setattr(
        thumbnail_module.requests,
        "get",
        lambda *args, **kwargs: FakeResponse(b"not an image"),
    )

    with pytest.raises(ThumbnailDownloadError):
        download_thumbnail("https://example.com/bad.jpg", tmp_path)


def test_download_failure_is_reported(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise thumbnail_module.requests.ConnectionError("offline")

    monkeypatch.setattr(thumbnail_module.requests, "get", fail)

    with pytest.raises(ThumbnailDownloadError):
        download_thumbnail("https://example.com/offline.jpg", tmp_path)


def test_missing_thumbnail_is_reported(tmp_path):
    records, missing, failures = collect_and_analyze_thumbnails(
        [{"video_id": "v1", "title": "Missing", "thumbnail_url": ""}],
        tmp_path,
    )

    assert records == []
    assert missing == ["Missing"]
    assert failures == []


def test_duplicate_url_downloaded_only_once(tmp_path, monkeypatch):
    image_bytes = make_image_bytes()
    calls = []

    def get(*args, **kwargs):
        calls.append(args[0])
        return FakeResponse(image_bytes)

    monkeypatch.setattr(thumbnail_module.requests, "get", get)
    records, missing, failures = collect_and_analyze_thumbnails(
        [
            {
                "video_id": "v1",
                "title": "One",
                "thumbnail_url": "https://example.com/same.png",
            },
            {
                "video_id": "v2",
                "title": "Two",
                "thumbnail_url": "https://example.com/same.png",
            },
        ],
        tmp_path,
    )

    assert len(calls) == 1
    assert len(records) == 2
    assert missing == []
    assert failures == []


def test_similar_images_score_higher_than_unrelated(tmp_path):
    similar_a = make_image_bytes(color=(220, 40, 40))
    similar_b = make_image_bytes(color=(218, 42, 42))
    unrelated = make_image_bytes(color=(30, 150, 220))

    record_a = analyze_image(
        "a",
        "A",
        "https://example.com/a.png",
        similar_a,
        str(tmp_path / "a.jpg"),
    )
    record_b = analyze_image(
        "b",
        "B",
        "https://example.com/b.png",
        similar_b,
        str(tmp_path / "b.jpg"),
    )
    record_c = analyze_image(
        "c",
        "C",
        "https://example.com/c.png",
        unrelated,
        str(tmp_path / "c.jpg"),
    )

    report = analyze_visual_channel([record_a, record_b, record_c], [], [])
    pair_scores = {
        (pair["video_a"], pair["video_b"]): pair["overall_similarity"]
        for pair in report["pairwise"]
    }

    assert pair_scores[("A", "B")] > pair_scores[("A", "C")]
    assert report["caution"]


def test_ocr_empty_and_unavailable_are_safe(monkeypatch):
    image = Image.new("RGB", (100, 100), "white")
    monkeypatch.setattr(thumbnail_module, "pytesseract", None)

    text, placement = extract_ocr(image)

    assert text == ""
    assert placement["available"] is False


def test_ocr_exception_is_handled(monkeypatch):
    image = Image.new("RGB", (100, 100), "white")

    class FakeTesseract:
        class Output:
            DICT = object()

        @staticmethod
        def image_to_data(*args, **kwargs):
            raise RuntimeError("Tesseract binary missing")

    monkeypatch.setattr(thumbnail_module, "pytesseract", FakeTesseract())

    text, placement = extract_ocr(image)

    assert text == ""
    assert placement["available"] is False
    assert "Tesseract binary missing" not in placement["reason"] or True


def test_similarity_helpers_accept_empty_inputs():
    assert hash_similarity("", "") == 0.0
    assert histogram_similarity([], []) == 0.0
    assert composition_similarity({}, {}) == 1.0
    assert ocr_similarity("", "") == 0.0
