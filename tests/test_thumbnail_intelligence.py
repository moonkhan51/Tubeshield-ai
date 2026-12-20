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
    ocr_placement_similarity,
    ocr_similarity,
)
from modules.youtube_fetcher import best_thumbnail_url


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
    def __init__(
        self,
        content=b"",
        status_error=None,
        status_code=200,
        headers=None,
    ):
        self.content = content
        self.status_error = status_error
        self.status_code = status_code
        self.headers = headers or {}

    def raise_for_status(self):
        if self.status_error:
            raise self.status_error

    def iter_content(self, chunk_size):
        yield self.content

    def close(self):
        pass


def test_download_valid_thumbnail(tmp_path, monkeypatch):
    image_bytes = make_image_bytes()
    monkeypatch.setattr(
        thumbnail_module.requests,
        "get",
        lambda *args, **kwargs: FakeResponse(image_bytes),
    )

    content, cache_path = download_thumbnail(
        "https://img.youtube.com/vi/video123/hqdefault.jpg",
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
        download_thumbnail("https://i.ytimg.com/vi/video123/bad.jpg", tmp_path)


def test_download_failure_is_reported(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise thumbnail_module.requests.ConnectionError("offline")

    monkeypatch.setattr(thumbnail_module.requests, "get", fail)

    with pytest.raises(ThumbnailDownloadError):
        download_thumbnail("https://i.ytimg.com/vi/video123/offline.jpg", tmp_path)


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
                "thumbnail_url": "https://i.ytimg.com/vi/same.png",
            },
            {
                "video_id": "v2",
                "title": "Two",
                "thumbnail_url": "https://i.ytimg.com/vi/same.png",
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
        "https://i.ytimg.com/vi/a.png",
        similar_a,
        str(tmp_path / "a.jpg"),
    )
    record_b = analyze_image(
        "b",
        "B",
        "https://i.ytimg.com/vi/b.png",
        similar_b,
        str(tmp_path / "b.jpg"),
    )
    record_c = analyze_image(
        "c",
        "C",
        "https://i.ytimg.com/vi/c.png",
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
    assert placement["reason"] == "OCR unavailable: RuntimeError"


def test_ocr_extracts_text_and_normalized_placement(monkeypatch):
    class FakeTesseract:
        class Output:
            DICT = object()

        @staticmethod
        def image_to_data(*args, **kwargs):
            return {
                "text": ["BIG", "NEWS", ""],
                "left": [10, 70, 0],
                "top": [20, 21, 0],
            }

    monkeypatch.setattr(thumbnail_module, "pytesseract", FakeTesseract())
    text, placement = extract_ocr(Image.new("RGB", (200, 100), "white"))

    assert text == "BIG NEWS"
    assert placement["available"]
    assert placement["left"] == 0.2
    assert placement["top"] == 0.205
    assert ocr_placement_similarity(placement, placement) == 1.0


def test_similarity_helpers_accept_empty_inputs():
    assert hash_similarity("", "") == 0.0
    assert histogram_similarity([], []) == 0.0
    assert composition_similarity({}, {}) == 0.0
    assert ocr_similarity("", "") == 0.0


def test_hash_similarity_uses_bit_distance_and_rejects_malformed_hashes(monkeypatch):
    monkeypatch.setattr(thumbnail_module, "imagehash", None)

    assert hash_similarity("0000000000000000", "000000000000000f") == 0.9375
    assert hash_similarity("0000000000000000", "not-a-hash") == 0.0
    assert hash_similarity("00", "0000") == 0.0


def test_external_thumbnail_urls_are_rejected_before_request(tmp_path, monkeypatch):
    def unexpected_request(*args, **kwargs):
        raise AssertionError("request should not be made")

    monkeypatch.setattr(thumbnail_module.requests, "get", unexpected_request)

    with pytest.raises(ThumbnailDownloadError):
        download_thumbnail("http://127.0.0.1/private", tmp_path)
    with pytest.raises(ThumbnailDownloadError):
        download_thumbnail("https://example.com/image.jpg", tmp_path)
    with pytest.raises(ThumbnailDownloadError):
        download_thumbnail("https://i.ytimg.com.example.com/image.jpg", tmp_path)


def test_thumbnail_redirect_to_untrusted_host_is_rejected(tmp_path, monkeypatch):
    calls = []

    def get(url, **kwargs):
        calls.append(url)
        return FakeResponse(
            status_code=302,
            headers={"Location": "http://127.0.0.1/private"},
        )

    monkeypatch.setattr(thumbnail_module.requests, "get", get)

    with pytest.raises(ThumbnailDownloadError):
        download_thumbnail("https://i.ytimg.com/vi/video123/a.jpg", tmp_path)
    assert len(calls) == 1


def test_thumbnail_download_has_a_hard_size_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(
        thumbnail_module.requests,
        "get",
        lambda *args, **kwargs: FakeResponse(
            b"x" * (thumbnail_module.MAX_THUMBNAIL_BYTES + 1)
        ),
    )

    with pytest.raises(ThumbnailDownloadError, match="5 MB"):
        download_thumbnail("https://i.ytimg.com/vi/video123/a.jpg", tmp_path)


def test_duplicate_titles_remain_distinct_video_evidence(tmp_path):
    image_bytes = make_image_bytes()
    records = [
        analyze_image(
            "video-a",
            "Same title",
            "",
            image_bytes,
            str(tmp_path / "a.png"),
        ),
        analyze_image(
            "video-b",
            "Same title",
            "",
            image_bytes,
            str(tmp_path / "b.png"),
        ),
    ]

    report = analyze_visual_channel(records, [], [])

    assert report["pairwise"][0]["video_a_id"] == "video-a"
    assert report["pairwise"][0]["video_b_id"] == "video-b"
    assert report["pairwise"][0]["overall_similarity"] == 1.0
    assert report["repeated_templates"][0]["video_ids"] == ["video-a", "video-b"]


def test_color_histogram_detects_nearby_colors(tmp_path):
    image_a = Image.new("RGB", (100, 100), (220, 40, 40))
    image_b = Image.new("RGB", (100, 100), (218, 42, 42))

    histogram_a = thumbnail_module.extract_color_histogram(image_a)
    histogram_b = thumbnail_module.extract_color_histogram(image_b)

    assert histogram_similarity(histogram_a, histogram_b) == 1.0


def test_standard_thumbnail_resolution_preference():
    thumbnails = {
        "default": {"url": "default.jpg"},
        "high": {"url": "high.jpg"},
        "standard": {"url": "standard.jpg"},
        "maxres": {"url": "maxres.jpg"},
    }

    assert best_thumbnail_url(thumbnails) == "maxres.jpg"
    assert best_thumbnail_url(
        {"default": {"url": "default.jpg"}, "high": {"url": "high.jpg"}}
    ) == "high.jpg"
    assert best_thumbnail_url({}) == ""
