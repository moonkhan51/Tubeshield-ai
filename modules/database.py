"""SQLite database setup and persistence helpers."""

import sqlite3
import json
from pathlib import Path
from typing import Iterable


def initialize_database(database_path: Path) -> None:
    """Create the database tables used by the application."""
    database_path.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(database_path) as connection:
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
                FOREIGN KEY (analysis_id) REFERENCES channel_analyses(id)
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS analysis_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                analysis_id INTEGER NOT NULL UNIQUE,
                result_json TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (analysis_id) REFERENCES channel_analyses(id)
            )
            """
        )


def create_analysis(database_path: Path, channel_url: str, channel_id: str | None) -> int:
    """Store a channel analysis request and return its database ID."""
    with sqlite3.connect(database_path) as connection:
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
    with sqlite3.connect(database_path) as connection:
        connection.executemany(
            """
            INSERT INTO fetched_videos (
                analysis_id, video_id, title, description, published_at,
                thumbnail_url, view_count, like_count, comment_count
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                )
                for video in videos
            ],
        )


def save_analysis_result(database_path: Path, analysis_id: int, report: dict) -> None:
    """Persist one serializable content-analysis report for an analysis."""
    with sqlite3.connect(database_path) as connection:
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
    with sqlite3.connect(database_path) as connection:
        row = connection.execute(
            "SELECT result_json FROM analysis_results WHERE analysis_id = ?",
            (analysis_id,),
        ).fetchone()
    return json.loads(row[0]) if row else None
