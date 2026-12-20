"""Public thumbnail collection and explainable visual similarity analysis."""

from collections import Counter
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
import hashlib
import io
from pathlib import Path
from typing import Iterable
import re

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


class ThumbnailDownloadError(RuntimeError):
    """Raised when a thumbnail cannot be downloaded or decoded."""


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
    ocr_text: str
    ocr_placement: dict
    composition: dict


@dataclass
class VisualPair:
    video_a: str
    video_b: str
    overall_similarity: float
    perceptual_similarity: float
    difference_hash_similarity: float
    color_similarity: float
    composition_similarity: float
    ocr_similarity: float
    evidence: str


def download_thumbnail(
    url: str,
    cache_dir: Path,
    timeout: float = 10.0,
) -> tuple[bytes, str]:
    """Download and validate a publicly accessible thumbnail image."""
    if not url:
        raise ThumbnailDownloadError("Thumbnail URL is missing.")

    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        response = requests.get(url, timeout=timeout, stream=True)
        response.raise_for_status()
        content = response.content
    except requests.RequestException as exc:
        raise ThumbnailDownloadError("Thumbnail download failed.") from exc

    if not content:
        raise ThumbnailDownloadError("Thumbnail response was empty.")

    try:
        with Image.open(io.BytesIO(content)) as image:
            image.verify()
    except Exception as exc:
        raise ThumbnailDownloadError("Thumbnail is not a valid image.") from exc

    sha256 = hashlib.sha256(content).hexdigest()
    cache_path = cache_dir / f"{sha256}.jpg"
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
    sha256 = hashlib.sha256(image_bytes).hexdigest()
    with Image.open(io.BytesIO(image_bytes)) as opened:
        image = opened.convert("RGB")
        width, height = image.size
        dominant_colors = extract_dominant_colors(image)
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
    sha256 = hashlib.sha256(image_bytes).hexdigest()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{sha256}.jpg"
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
        except ThumbnailDownloadError as exc:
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
    if not hash_a or not hash_b:
        return 0.0
    try:
        if imagehash is not None:
            distance = imagehash.hex_to_hash(hash_a) - imagehash.hex_to_hash(hash_b)
            return round(max(0.0, 1 - distance / 64), 4)
    except Exception:
        pass

    max_length = max(len(hash_a), len(hash_b))
    if not max_length:
        return 0.0
    differing = sum(
        char_a != char_b
        for char_a, char_b in zip(hash_a.zfill(max_length), hash_b.zfill(max_length))
    )
    return round(1 - differing / max_length, 4)


def histogram_similarity(colors_a: list[dict], colors_b: list[dict]) -> float:
    """Compare dominant palette percentages as a simple interpretable score."""
    if not colors_a or not colors_b:
        return 0.0
    palette_a = {item["hex"]: item["percentage"] for item in colors_a}
    palette_b = {item["hex"]: item["percentage"] for item in colors_b}
    keys = set(palette_a) | set(palette_b)
    vector_a = np.array([palette_a.get(key, 0.0) for key in keys], dtype=float)
    vector_b = np.array([palette_b.get(key, 0.0) for key in keys], dtype=float)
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
    vector_a = np.array([composition_a.get(key, 0.0) for key in keys], dtype=float)
    vector_b = np.array([composition_b.get(key, 0.0) for key in keys], dtype=float)
    distance = float(np.linalg.norm(vector_a - vector_b) / np.sqrt(len(keys)))
    return round(max(0.0, 1 - distance), 4)


def ocr_similarity(text_a: str, text_b: str) -> float:
    if not text_a or not text_b:
        return 0.0
    return round(SequenceMatcher(None, text_a.lower(), text_b.lower()).ratio(), 4)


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
            findings.setdefault(phrase, set()).add(record.title)
    return [
        {"phrase": phrase, "video_titles": sorted(titles)}
        for phrase, titles in findings.items()
        if len(titles) >= 2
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
                record_a.dominant_colors,
                record_b.dominant_colors,
            )
            composition = composition_similarity(
                record_a.composition,
                record_b.composition,
            )
            ocr = ocr_similarity(record_a.ocr_text, record_b.ocr_text)
            overall = round(
                0.35 * perceptual
                + 0.25 * difference
                + 0.20 * color
                + 0.15 * composition
                + 0.05 * ocr,
                4,
            )
            evidence = (
                f"pHash={perceptual:.2f}; dHash={difference:.2f}; "
                f"color={color:.2f}; composition={composition:.2f}; "
                f"OCR={ocr:.2f}"
            )
            pairs.append(
                asdict(
                    VisualPair(
                        video_a=record_a.title,
                        video_b=record_b.title,
                        overall_similarity=overall,
                        perceptual_similarity=perceptual,
                        difference_hash_similarity=difference,
                        color_similarity=color,
                        composition_similarity=composition,
                        ocr_similarity=ocr,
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

    record_by_title = {record.title: index for index, record in enumerate(records)}
    for pair in pairs:
        if pair["overall_similarity"] >= 0.78:
            left = record_by_title[pair["video_a"]]
            right = record_by_title[pair["video_b"]]
            union(left, right)

    groups = {}
    for index, record in enumerate(records):
        root = find(index)
        groups.setdefault(root, []).append(record.title)
    repeated_templates = [
        titles
        for titles in groups.values()
        if len(titles) >= 2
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
