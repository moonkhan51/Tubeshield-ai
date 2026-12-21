"""Public thumbnail collection and explainable visual similarity analysis."""

from collections import Counter
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
import hashlib
import io
import math
from pathlib import Path
from typing import Iterable
import re
import warnings
from urllib.parse import urljoin, urlsplit

import numpy as np
import requests
from PIL import Image, ImageFilter

try:
    import imagehash
except ImportError:
    imagehash = None

try:
    import pytesseract
except ImportError:
    pytesseract = None


def _configure_tesseract_command() -> None:
    """Locate a Tesseract executable when it is installed but not on PATH."""
    if pytesseract is None:
        return
    import os
    import shutil

    configured = os.getenv("TESSERACT_CMD", "").strip()
    if configured and Path(configured).is_file():
        pytesseract.pytesseract.tesseract_cmd = configured
        return
    if shutil.which("tesseract"):
        return
    for candidate in (
        Path(os.getenv("ProgramFiles", r"C:\Program Files")) / "Tesseract-OCR" / "tesseract.exe",
        Path(os.getenv("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Tesseract-OCR" / "tesseract.exe",
        Path(os.getenv("LOCALAPPDATA", "")) / "Programs" / "Tesseract-OCR" / "tesseract.exe",
    ):
        if candidate.is_file():
            pytesseract.pytesseract.tesseract_cmd = str(candidate)
            return


_configure_tesseract_command()


class ThumbnailDownloadError(RuntimeError):
    """Raised when a thumbnail cannot be downloaded or decoded."""


MAX_THUMBNAIL_BYTES = 5 * 1024 * 1024
MAX_THUMBNAIL_PIXELS = 20_000_000
MAX_REDIRECTS = 3
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}


@dataclass
class ThumbnailAnalysis:
    video_id: str
    title: str
    source_url: str
    cached_path: str
    image_sha256: str
    width: int
    height: int
    phash: str
    dhash: str
    dominant_colors: list[dict]
    color_histogram: list[float]
    ocr_text: str
    ocr_placement: dict
    composition: dict


@dataclass
class VisualPair:
    video_a_id: str
    video_a: str
    video_b_id: str
    video_b: str
    overall_similarity: float
    perceptual_similarity: float
    difference_hash_similarity: float
    color_similarity: float
    composition_similarity: float
    ocr_similarity: float
    ocr_placement_similarity: float
    evidence: str


def _validate_thumbnail_url(url: str) -> None:
    """Only allow HTTPS URLs on YouTube's public image CDN domains."""
    try:
        parsed = urlsplit(url)
        hostname = (parsed.hostname or "").lower().rstrip(".")
        port = parsed.port
    except ValueError as exc:
        raise ThumbnailDownloadError("Thumbnail URL is invalid.") from exc

    allowed_host = (
        hostname == "ytimg.com"
        or hostname.endswith(".ytimg.com")
        or hostname == "img.youtube.com"
        or hostname == "ggpht.com"
        or hostname.endswith(".ggpht.com")
    )
    if (
        parsed.scheme != "https"
        or not allowed_host
        or parsed.username is not None
        or parsed.password is not None
        or port not in (None, 443)
    ):
        raise ThumbnailDownloadError("Thumbnail URL is not on an allowed HTTPS image host.")


def _read_bounded_image_response(url: str, timeout: float) -> tuple[bytes, str]:
    """Follow a small number of safe redirects and enforce a response size limit."""
    current_url = url
    for _ in range(MAX_REDIRECTS + 1):
        _validate_thumbnail_url(current_url)
        try:
            response = requests.get(
                current_url,
                timeout=(3.05, timeout),
                stream=True,
                allow_redirects=False,
            )
        except requests.RequestException as exc:
            raise ThumbnailDownloadError("Thumbnail download failed.") from exc

        try:
            if response.status_code in {301, 302, 303, 307, 308}:
                location = response.headers.get("Location")
                if not location:
                    raise ThumbnailDownloadError("Thumbnail redirect had no destination.")
                current_url = urljoin(current_url, location)
                continue

            response.raise_for_status()
            content_length = response.headers.get("Content-Length")
            if content_length:
                try:
                    if int(content_length) > MAX_THUMBNAIL_BYTES:
                        raise ThumbnailDownloadError("Thumbnail exceeds the 5 MB size limit.")
                except ValueError as exc:
                    raise ThumbnailDownloadError("Thumbnail response size is invalid.") from exc

            chunks = []
            total_bytes = 0
            for chunk in response.iter_content(chunk_size=64 * 1024):
                if not chunk:
                    continue
                total_bytes += len(chunk)
                if total_bytes > MAX_THUMBNAIL_BYTES:
                    raise ThumbnailDownloadError("Thumbnail exceeds the 5 MB size limit.")
                chunks.append(chunk)
            return b"".join(chunks), current_url
        except requests.RequestException as exc:
            raise ThumbnailDownloadError("Thumbnail download failed.") from exc
        finally:
            response.close()

    raise ThumbnailDownloadError("Thumbnail redirected too many times.")


def _validate_image_bytes(content: bytes) -> str:
    """Validate image format, payload size and decoded pixel count."""
    if not content:
        raise ThumbnailDownloadError("Thumbnail response was empty.")
    if len(content) > MAX_THUMBNAIL_BYTES:
        raise ThumbnailDownloadError("Thumbnail exceeds the 5 MB size limit.")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(content)) as image:
                image_format = image.format
                if image_format not in ALLOWED_IMAGE_FORMATS:
                    raise ThumbnailDownloadError("Thumbnail image format is not supported.")
                if image.width * image.height > MAX_THUMBNAIL_PIXELS:
                    raise ThumbnailDownloadError(
                        "Thumbnail image dimensions exceed the safe limit."
                    )
                image.verify()
                return image_format
    except ThumbnailDownloadError:
        raise
    except Exception as exc:
        raise ThumbnailDownloadError("Thumbnail is not a valid image.") from exc


def download_thumbnail(
    url: str,
    cache_dir: Path,
    timeout: float = 10.0,
) -> tuple[bytes, str]:
    """Download and validate a publicly accessible thumbnail image."""
    if not url:
        raise ThumbnailDownloadError("Thumbnail URL is missing.")
    try:
        timeout = float(timeout)
    except (TypeError, ValueError) as exc:
        raise ThumbnailDownloadError("Thumbnail timeout must be a positive number.") from exc
    if not math.isfinite(timeout) or timeout <= 0 or timeout > 30:
        raise ThumbnailDownloadError("Thumbnail timeout must be between 0 and 30 seconds.")

    cache_dir.mkdir(parents=True, exist_ok=True)
    content, _ = _read_bounded_image_response(url, timeout)
    image_format = _validate_image_bytes(content)

    sha256 = hashlib.sha256(content).hexdigest()
    extension = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}[image_format]
    cache_path = cache_dir / f"{sha256}.{extension}"
    if not cache_path.exists():
        cache_path.write_bytes(content)
    return content, str(cache_path)


def extract_dominant_colors(
    image: Image.Image,
    count: int = 5,
) -> list[dict]:
    """Extract a small dominant-color palette."""
    quantized = image.convert("RGB").resize((96, 96)).quantize(
        colors=32,
        method=Image.Quantize.MEDIANCUT,
    )
    palette = quantized.getpalette()
    if hasattr(quantized, "get_flattened_data"):
        pixels = quantized.get_flattened_data()
    else:
        pixels = quantized.getdata()
    color_counts = Counter(pixels)
    total = sum(color_counts.values())
    colors = []

    for palette_index, occurrences in color_counts.most_common(count):
        offset = palette_index * 3
        rgb = tuple(palette[offset:offset + 3])
        colors.append(
            {
                "hex": "#{:02x}{:02x}{:02x}".format(*rgb),
                "percentage": round(occurrences * 100 / total, 2),
            }
        )
    return colors


def extract_ocr(
    image: Image.Image,
) -> tuple[str, dict]:
    """Extract OCR text and normalized placement when Tesseract is available."""
    if pytesseract is None:
        return "", {"available": False, "reason": "OCR library not installed"}

    try:
        data = pytesseract.image_to_data(
            image,
            output_type=pytesseract.Output.DICT,
            config="--psm 11",
        )
    except Exception as exc:
        return "", {
            "available": False,
            "reason": f"OCR unavailable: {type(exc).__name__}",
        }

    words = [
        str(word).strip()
        for word in data.get("text", [])
        if str(word).strip()
    ]
    text = clean_ocr_text(" ".join(words))
    if not text:
        return "", {"available": True, "left": None, "top": None, "words": 0}

    positions = [
        (
            int(data["left"][index]),
            int(data["top"][index]),
        )
        for index, word in enumerate(data.get("text", []))
        if str(word).strip()
    ]
    if positions:
        width = max(image.width, 1)
        height = max(image.height, 1)
        left = round(sum(point[0] for point in positions) / len(positions) / width, 4)
        top = round(sum(point[1] for point in positions) / len(positions) / height, 4)
    else:
        left, top = None, None

    return text, {
        "available": True,
        "left": left,
        "top": top,
        "words": len(words),
    }


def clean_ocr_text(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text or "")
    return re.sub(r"\s+", " ", text).strip()


def analyze_image(
    video_id: str,
    title: str,
    source_url: str,
    image_bytes: bytes,
    cache_path: str,
) -> ThumbnailAnalysis:
    """Create explainable visual fingerprints for one thumbnail."""
    _validate_image_bytes(image_bytes)
    sha256 = hashlib.sha256(image_bytes).hexdigest()
    with Image.open(io.BytesIO(image_bytes)) as opened:
        image = opened.convert("RGB")
        width, height = image.size
        dominant_colors = extract_dominant_colors(image)
        color_histogram = extract_color_histogram(image)
        ocr_text, ocr_placement = extract_ocr(image)

        if imagehash is not None:
            phash = str(imagehash.phash(image))
            dhash = str(imagehash.dhash(image))
        else:
            phash = _fallback_hash(image, perceptual=True)
            dhash = _fallback_hash(image, perceptual=False)

        composition = _composition_features(image)

    return ThumbnailAnalysis(
        video_id=video_id,
        title=title,
        source_url=source_url,
        cached_path=cache_path,
        image_sha256=sha256,
        width=width,
        height=height,
        phash=phash,
        dhash=dhash,
        dominant_colors=dominant_colors,
        color_histogram=color_histogram,
        ocr_text=ocr_text,
        ocr_placement=ocr_placement,
        composition=composition,
    )


def analyze_uploaded_thumbnail(
    video_id: str,
    title: str,
    image_bytes: bytes,
    cache_dir: Path,
) -> ThumbnailAnalysis:
    """Analyze a manually uploaded image and keep it in the local cache."""
    image_format = _validate_image_bytes(image_bytes)
    sha256 = hashlib.sha256(image_bytes).hexdigest()
    cache_dir.mkdir(parents=True, exist_ok=True)
    extension = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}[image_format]
    cache_path = cache_dir / f"{sha256}.{extension}"
    if not cache_path.exists():
        cache_path.write_bytes(image_bytes)
    return analyze_image(
        video_id,
        title,
        "manual upload",
        image_bytes,
        str(cache_path),
    )


def _fallback_hash(image: Image.Image, perceptual: bool) -> str:
    gray = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS))
    if perceptual:
        low = np.asarray(image.convert("L").resize((8, 8), Image.Resampling.LANCZOS))
        threshold = low.mean()
        bits = (low > threshold).flatten()
    else:
        bits = (gray[:, 1:] > gray[:, :-1]).flatten()
    return "".join("1" if bit else "0" for bit in bits)


def _composition_features(image: Image.Image) -> dict:
    small = image.resize((64, 64)).convert("RGB")
    rgb = np.asarray(small, dtype=np.float32)
    grayscale = np.asarray(small.convert("L"), dtype=np.float32)
    edges = np.asarray(
        small.convert("L").filter(ImageFilter.FIND_EDGES),
        dtype=np.float32,
    )

    height, width = grayscale.shape
    left_mean = float(rgb[:, :width // 2].mean())
    right_mean = float(rgb[:, width // 2:].mean())
    top_mean = float(rgb[:height // 2].mean())
    bottom_mean = float(rgb[height // 2:].mean())

    return {
        "brightness": round(float(grayscale.mean() / 255), 4),
        "contrast": round(float(grayscale.std() / 255), 4),
        "edge_density": round(float((edges > 40).mean()), 4),
        "left_right_balance": round(
            1 - abs(left_mean - right_mean) / 255,
            4,
        ),
        "top_bottom_balance": round(
            1 - abs(top_mean - bottom_mean) / 255,
            4,
        ),
    }


def extract_color_histogram(image: Image.Image) -> list[float]:
    """Build a normalized 8x8x8 RGB histogram for color comparisons."""
    pixels = np.asarray(image.convert("RGB"), dtype=np.uint8).reshape(-1, 3)
    histogram, _ = np.histogramdd(
        pixels,
        bins=(8, 8, 8),
        range=((0, 256), (0, 256), (0, 256)),
    )
    total = histogram.sum()
    if total:
        histogram /= total
    return histogram.flatten().round(6).tolist()


def collect_and_analyze_thumbnails(
    videos: Iterable[dict],
    cache_dir: Path,
    timeout: float = 10.0,
) -> tuple[list[ThumbnailAnalysis], list[str], list[dict]]:
    """Download and analyze thumbnails once per unique URL."""
    analyzed = []
    missing = []
    download_failures = []
    url_cache: dict[str, tuple[bytes, str]] = {}

    for video in videos:
        video_id = video.get("video_id") or ""
        title = video.get("title") or video_id or "Untitled video"
        url = video.get("thumbnail_url") or ""
        if not url:
            missing.append(title)
            continue

        try:
            if url not in url_cache:
                url_cache[url] = download_thumbnail(url, cache_dir, timeout)
            image_bytes, cache_path = url_cache[url]
            analyzed.append(
                analyze_image(
                    video_id,
                    title,
                    url,
                    image_bytes,
                    cache_path,
                )
            )
        except (ThumbnailDownloadError, OSError, ValueError) as exc:
            download_failures.append(
                {
                    "video_title": title,
                    "video_id": video_id,
                    "reason": str(exc),
                }
            )

    return analyzed, missing, download_failures


def hash_similarity(hash_a: str, hash_b: str) -> float:
    """Compare hexadecimal perceptual or difference hashes."""
    if (
        not hash_a
        or not hash_b
        or len(hash_a) != len(hash_b)
        or not re.fullmatch(r"[0-9a-fA-F]+", hash_a)
        or not re.fullmatch(r"[0-9a-fA-F]+", hash_b)
    ):
        return 0.0
    differing_bits = (int(hash_a, 16) ^ int(hash_b, 16)).bit_count()
    return round(1 - differing_bits / (len(hash_a) * 4), 4)


def histogram_similarity(colors_a: list[float], colors_b: list[float]) -> float:
    """Compare normalized fixed-bin RGB histograms using cosine similarity."""
    if not colors_a or not colors_b:
        return 0.0
    vector_a = np.asarray(colors_a, dtype=float)
    vector_b = np.asarray(colors_b, dtype=float)
    if vector_a.shape != vector_b.shape:
        return 0.0
    norm_a = np.linalg.norm(vector_a)
    norm_b = np.linalg.norm(vector_b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return round(float(np.dot(vector_a, vector_b) / (norm_a * norm_b)), 4)


def composition_similarity(
    composition_a: dict,
    composition_b: dict,
) -> float:
    """Compare normalized brightness, contrast, edge and balance features."""
    keys = (
        "brightness",
        "contrast",
        "edge_density",
        "left_right_balance",
        "top_bottom_balance",
    )
    if not all(key in composition_a and key in composition_b for key in keys):
        return 0.0
    vector_a = np.array([composition_a.get(key, 0.0) for key in keys], dtype=float)
    vector_b = np.array([composition_b.get(key, 0.0) for key in keys], dtype=float)
    distance = float(np.linalg.norm(vector_a - vector_b) / np.sqrt(len(keys)))
    return round(max(0.0, 1 - distance), 4)


def ocr_similarity(text_a: str, text_b: str) -> float:
    if not text_a or not text_b:
        return 0.0
    return round(SequenceMatcher(None, text_a.lower(), text_b.lower()).ratio(), 4)


def ocr_placement_similarity(placement_a: dict, placement_b: dict) -> float:
    """Compare normalized OCR text centroids, when both are available."""
    if not placement_a.get("available") or not placement_b.get("available"):
        return 0.0
    left_a, top_a = placement_a.get("left"), placement_a.get("top")
    left_b, top_b = placement_b.get("left"), placement_b.get("top")
    if None in (left_a, top_a, left_b, top_b):
        return 0.0
    distance = float(np.hypot(left_a - left_b, top_a - top_b))
    return round(max(0.0, 1 - distance / np.sqrt(2)), 4)


def repeated_ocr_phrases(records: Iterable[ThumbnailAnalysis]) -> list[dict]:
    """Find repeated OCR phrases across at least two thumbnails."""
    findings = {}
    for record in records:
        words = re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?", record.ocr_text.lower())
        seen = set()
        for index in range(len(words) - 2):
            phrase = " ".join(words[index:index + 3])
            if len(phrase) < 8 or phrase in seen:
                continue
            seen.add(phrase)
            findings.setdefault(phrase, {})[record.video_id] = record.title
    return [
        {
            "phrase": phrase,
            "video_ids": sorted(video_titles),
            "video_titles": sorted(video_titles.values()),
        }
        for phrase, video_titles in findings.items()
        if len(video_titles) >= 2
    ][:10]


def analyze_visual_channel(
    records: list[ThumbnailAnalysis],
    missing_thumbnails: list[str],
    download_failures: list[dict],
) -> dict:
    """Build a visual similarity report with evidence and cautions."""
    pairs = []
    for index, record_a in enumerate(records):
        for record_b in records[index + 1:]:
            perceptual = hash_similarity(record_a.phash, record_b.phash)
            difference = hash_similarity(record_a.dhash, record_b.dhash)
            color = histogram_similarity(
                record_a.color_histogram,
                record_b.color_histogram,
            )
            composition = composition_similarity(
                record_a.composition,
                record_b.composition,
            )
            ocr = ocr_similarity(record_a.ocr_text, record_b.ocr_text)
            placement = ocr_placement_similarity(
                record_a.ocr_placement,
                record_b.ocr_placement,
            )
            components = [
                (perceptual, 0.30),
                (difference, 0.20),
                (color, 0.20),
                (composition, 0.15),
            ]
            if record_a.ocr_text and record_b.ocr_text:
                components.append((ocr, 0.10))
            if (
                record_a.ocr_placement.get("available")
                and record_b.ocr_placement.get("available")
                and record_a.ocr_placement.get("left") is not None
                and record_b.ocr_placement.get("left") is not None
            ):
                components.append((placement, 0.05))
            total_weight = sum(weight for _, weight in components)
            overall = round(
                sum(score * weight for score, weight in components) / total_weight,
                4,
            )
            if record_a.image_sha256 == record_b.image_sha256:
                overall = 1.0
            evidence = (
                f"pHash={perceptual:.2f}; dHash={difference:.2f}; "
                f"color={color:.2f}; composition={composition:.2f}; "
                f"OCR={ocr:.2f}; OCR placement={placement:.2f}"
            )
            pairs.append(
                asdict(
                    VisualPair(
                        video_a_id=record_a.video_id,
                        video_a=record_a.title,
                        video_b_id=record_b.video_id,
                        video_b=record_b.title,
                        overall_similarity=overall,
                        perceptual_similarity=perceptual,
                        difference_hash_similarity=difference,
                        color_similarity=color,
                        composition_similarity=composition,
                        ocr_similarity=ocr,
                        ocr_placement_similarity=placement,
                        evidence=evidence,
                    )
                )
            )

    pairs.sort(key=lambda pair: pair["overall_similarity"], reverse=True)

    parent = list(range(len(records)))

    def find(value):
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(left, right):
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    for pair in pairs:
        if pair["overall_similarity"] >= 0.78:
            left = next(
                index for index, record in enumerate(records)
                if record.video_id == pair["video_a_id"]
            )
            right = next(
                index for index, record in enumerate(records)
                if record.video_id == pair["video_b_id"]
            )
            union(left, right)

    groups: dict[int, list[ThumbnailAnalysis]] = {}
    for index, record in enumerate(records):
        root = find(index)
        groups.setdefault(root, []).append(record)
    repeated_templates = [
        {
            "video_ids": [record.video_id for record in group],
            "video_titles": [record.title for record in group],
        }
        for group in groups.values()
        if len(group) >= 2
    ]

    dominant_colors = []
    for record in records:
        for color in record.dominant_colors:
            dominant_colors.append(
                {
                    "video_title": record.title,
                    "hex": color["hex"],
                    "percentage": color["percentage"],
                }
            )

    recommendations = []
    if repeated_templates:
        recommendations.append(
            "Consider changing thumbnail arrangement, focal position, background "
            "style or headline placement to create more distinct visual identities."
        )
    if pairs and pairs[0]["overall_similarity"] >= 0.78:
        recommendations.append(
            "Review the highest-ranked pairs for intentionally reused templates; "
            "compare the displayed evidence before changing consistent branding."
        )
    if not repeated_templates:
        recommendations.append(
            "No repeated visual template reached the current 78% group threshold."
        )

    return {
        "thumbnails_analyzed": len(records),
        "missing_thumbnails": sorted(set(missing_thumbnails)),
        "download_failures": download_failures,
        "pairwise": pairs,
        "most_similar_pairs": pairs[:10],
        "repeated_templates": repeated_templates,
        "repeated_ocr_phrases": repeated_ocr_phrases(records),
        "dominant_colors": dominant_colors[:30],
        "recommendations": recommendations,
        "score_explanation": {
            "phash": "Perceptual structure similarity",
            "dhash": "Edge and gradient arrangement similarity",
            "color": "Dominant palette percentage similarity",
            "composition": "Brightness, contrast, edge and balance similarity",
            "ocr": "OCR headline text sequence similarity",
            "overall": "Weighted evidence score; not proof of copied content",
        },
        "caution": (
            "Visual similarity is descriptive evidence only. Similar colors or "
            "channel branding do not prove repetitive production or a policy violation."
        ),
    }
