"""SQLite database setup and persistence helpers."""

import json
import sqlite3
from pathlib import Path
from typing import Iterable


def _connect(database_path: Path) -> sqlite3.Connection:
    """Open a database connection with relational integrity enabled."""
    connection = sqlite3.connect(database_path)
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_database(database_path: Path) -> None:
    """Create the database tables used by the application."""
    database_path.parent.mkdir(parents=True, exist_ok=True)

    with _connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS channel_analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                channel_url TEXT NOT NULL,
                channel_id TEXT,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS fetched_videos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                analysis_id INTEGER,
                video_id TEXT NOT NULL,
                title TEXT NOT NULL,
                description TEXT,
                published_at TEXT,
                thumbnail_url TEXT,
                view_count INTEGER,
                like_count INTEGER,
                comment_count INTEGER,
                tags_json TEXT,
                duration_seconds INTEGER,
                is_short INTEGER,
                made_for_kids INTEGER,
                category_id TEXT,
                FOREIGN KEY (analysis_id) REFERENCES channel_analyses(id)
            )
            """
        )
        video_columns = {
            row[1]
            for row in connection.execute("PRAGMA table_info(fetched_videos)")
        }
        for column_name, column_type in (
            ("tags_json", "TEXT"),
            ("duration_seconds", "INTEGER"),
            ("is_short", "INTEGER"),
            ("made_for_kids", "INTEGER"),
            ("category_id", "TEXT"),
        ):
            if column_name not in video_columns:
                connection.execute(
                    f"ALTER TABLE fetched_videos ADD COLUMN {column_name} {column_type}"
                )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS analysis_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                analysis_id INTEGER NOT NULL UNIQUE,
                result_json TEXT NOT NULL,
                visual_result_json TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (analysis_id) REFERENCES channel_analyses(id)
            )
            """
        )
        columns = {
            row[1]
            for row in connection.execute("PRAGMA table_info(analysis_results)")
        }
        if "visual_result_json" not in columns:
            connection.execute(
                "ALTER TABLE analysis_results ADD COLUMN visual_result_json TEXT"
            )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS thumbnail_metadata (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                analysis_id INTEGER NOT NULL,
                video_id TEXT NOT NULL,
                title TEXT,
                source_url TEXT,
                cached_path TEXT,
                image_sha256 TEXT,
                width INTEGER,
                height INTEGER,
                phash TEXT,
                dhash TEXT,
                dominant_colors TEXT,
                color_histogram TEXT,
                ocr_text TEXT,
                ocr_placement_json TEXT,
                composition_json TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(analysis_id, video_id),
                FOREIGN KEY (analysis_id) REFERENCES channel_analyses(id)
            )
            """
        )
        thumbnail_columns = {
            row[1]
            for row in connection.execute("PRAGMA table_info(thumbnail_metadata)")
        }
        for column_name in (
            "color_histogram",
            "ocr_placement_json",
            "composition_json",
        ):
            if column_name not in thumbnail_columns:
                connection.execute(
                    f"ALTER TABLE thumbnail_metadata ADD COLUMN {column_name} TEXT"
                )


def create_analysis(database_path: Path, channel_url: str, channel_id: str | None) -> int:
    """Store a channel analysis request and return its database ID."""
    with _connect(database_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO channel_analyses (channel_url, channel_id, status)
            VALUES (?, ?, 'fetched')
            """,
            (channel_url, channel_id),
        )
        return int(cursor.lastrowid)


def save_videos(database_path: Path, analysis_id: int, videos: Iterable[dict]) -> None:
    """Save fetched video metadata."""
    with _connect(database_path) as connection:
        connection.executemany(
            """
            INSERT INTO fetched_videos (
                analysis_id, video_id, title, description, published_at,
                thumbnail_url, view_count, like_count, comment_count,
                tags_json, duration_seconds, is_short, made_for_kids, category_id
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    analysis_id,
                    video["video_id"],
                    video["title"],
                    video.get("description", ""),
                    video.get("published_at"),
                    video.get("thumbnail_url"),
                    video.get("view_count"),
                    video.get("like_count"),
                    video.get("comment_count"),
                    json.dumps(video.get("tags", []), ensure_ascii=False),
                    video.get("duration_seconds"),
                    int(video["is_short"]) if video.get("is_short") is not None else None,
                    int(video["made_for_kids"])
                    if video.get("made_for_kids") is not None
                    else None,
                    video.get("category_id"),
                )
                for video in videos
            ],
        )


def save_analysis_result(database_path: Path, analysis_id: int, report: dict) -> None:
    """Persist one serializable content-analysis report for an analysis."""
    with _connect(database_path) as connection:
        connection.execute(
            """
            INSERT INTO analysis_results (analysis_id, result_json)
            VALUES (?, ?)
            ON CONFLICT(analysis_id) DO UPDATE SET
                result_json = excluded.result_json,
                created_at = CURRENT_TIMESTAMP
            """,
            (analysis_id, json.dumps(report, ensure_ascii=False)),
        )


def load_analysis_result(database_path: Path, analysis_id: int) -> dict | None:
    """Load a stored content-analysis report."""
    with _connect(database_path) as connection:
        row = connection.execute(
            "SELECT result_json FROM analysis_results WHERE analysis_id = ?",
            (analysis_id,),
        ).fetchone()
    return json.loads(row[0]) if row else None


def save_thumbnail_metadata(
    database_path: Path,
    analysis_id: int,
    thumbnails: Iterable[dict],
) -> None:
    """Persist thumbnail fingerprints and OCR metadata for one analysis."""
    with _connect(database_path) as connection:
        connection.executemany(
            """
            INSERT INTO thumbnail_metadata (
                analysis_id, video_id, title, source_url, cached_path,
                image_sha256, width, height, phash, dhash,
                dominant_colors, color_histogram, ocr_text,
                ocr_placement_json, composition_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(analysis_id, video_id) DO UPDATE SET
                title = excluded.title,
                source_url = excluded.source_url,
                cached_path = excluded.cached_path,
                image_sha256 = excluded.image_sha256,
                width = excluded.width,
                height = excluded.height,
                phash = excluded.phash,
                dhash = excluded.dhash,
                dominant_colors = excluded.dominant_colors,
                color_histogram = excluded.color_histogram,
                ocr_text = excluded.ocr_text,
                ocr_placement_json = excluded.ocr_placement_json,
                composition_json = excluded.composition_json,
                created_at = CURRENT_TIMESTAMP
            """,
            [
                (
                    analysis_id,
                    thumbnail["video_id"],
                    thumbnail.get("title"),
                    thumbnail.get("source_url"),
                    thumbnail.get("cached_path"),
                    thumbnail.get("image_sha256"),
                    thumbnail.get("width"),
                    thumbnail.get("height"),
                    thumbnail.get("phash"),
                    thumbnail.get("dhash"),
                    json.dumps(thumbnail.get("dominant_colors", [])),
                    json.dumps(thumbnail.get("color_histogram", [])),
                    thumbnail.get("ocr_text", ""),
                    json.dumps(thumbnail.get("ocr_placement", {})),
                    json.dumps(thumbnail.get("composition", {})),
                )
                for thumbnail in thumbnails
            ],
        )


def save_visual_analysis_result(
    database_path: Path,
    analysis_id: int,
    report: dict,
) -> None:
    """Persist visual intelligence evidence in the existing analysis row."""
    with _connect(database_path) as connection:
        connection.execute(
            """
            INSERT INTO analysis_results (
                analysis_id, result_json, visual_result_json
            )
            VALUES (?, '{}', ?)
            ON CONFLICT(analysis_id) DO UPDATE SET
                visual_result_json = excluded.visual_result_json
            """,
            (analysis_id, json.dumps(report, ensure_ascii=False)),
        )


def load_visual_analysis_result(
    database_path: Path,
    analysis_id: int,
) -> dict | None:
    """Load a stored visual intelligence report."""
    with _connect(database_path) as connection:
        row = connection.execute(
            "SELECT visual_result_json FROM analysis_results WHERE analysis_id = ?",
            (analysis_id,),
        ).fetchone()
    return json.loads(row[0]) if row and row[0] else None
