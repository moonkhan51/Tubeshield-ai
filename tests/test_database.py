import sqlite3

import pytest

from modules.database import (
    create_analysis,
    initialize_database,
    load_analysis_result,
    save_analysis_result,
    save_videos,
    load_visual_analysis_result,
    save_thumbnail_metadata,
    save_visual_analysis_result,
)


def test_database_initialization_is_idempotent(tmp_path):
    database_path = tmp_path / "test.db"

    initialize_database(database_path)
    initialize_database(database_path)

    with sqlite3.connect(database_path) as connection:
        names = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }

    assert {"channel_analyses", "fetched_videos"} <= names


def test_analysis_and_video_persistence(tmp_path):
    database_path = tmp_path / "test.db"
    initialize_database(database_path)
    analysis_id = create_analysis(
        database_path,
        "@TubeCreator",
        "UC123",
    )
    save_videos(
        database_path,
        analysis_id,
        [
            {
                "video_id": "video1",
                "title": "Test video",
                "description": "",
                "published_at": "2026-01-01T00:00:00Z",
                "thumbnail_url": "https://example.com/thumb.jpg",
                "view_count": 10,
                "like_count": 2,
                "comment_count": 1,
            }
        ],
    )

    with sqlite3.connect(database_path) as connection:
        analysis = connection.execute(
            "SELECT channel_url, channel_id, status FROM channel_analyses"
        ).fetchone()
        video = connection.execute(
            "SELECT video_id, title FROM fetched_videos"
        ).fetchone()

    assert analysis == ("@TubeCreator", "UC123", "fetched")
    assert video == ("video1", "Test video")


def test_analysis_result_persistence(tmp_path):
    database_path = tmp_path / "test.db"
    initialize_database(database_path)
    analysis_id = create_analysis(database_path, "@TubeCreator", "UC123")
    report = {
        "videos_analyzed": 2,
        "missing_transcripts": [],
        "recommendations": ["Review repeated openings."],
        "risk_intelligence": {
            "summary": {"status": "ASSESSED", "level": "Low"},
            "reused_content": {"status": "NOT ASSESSED"},
        },
    }

    save_analysis_result(database_path, analysis_id, report)
    report["videos_analyzed"] = 3
    save_analysis_result(database_path, analysis_id, report)

    loaded = load_analysis_result(database_path, analysis_id)
    assert loaded["videos_analyzed"] == 3
    assert loaded["risk_intelligence"]["reused_content"]["status"] == "NOT ASSESSED"


def test_initialize_database_migrates_existing_legacy_database(tmp_path):
    database_path = tmp_path / "legacy.db"
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE channel_analyses (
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
            INSERT INTO channel_analyses (channel_url, channel_id, status)
            VALUES ('@legacy', 'UC123', 'fetched')
            """
        )

    initialize_database(database_path)

    with sqlite3.connect(database_path) as connection:
        analysis = connection.execute(
            "SELECT channel_url FROM channel_analyses"
        ).fetchone()
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }

    assert analysis == ("@legacy",)
    assert {"channel_analyses", "fetched_videos", "analysis_results"} <= tables


def test_thumbnail_and_visual_result_persistence(tmp_path):
    database_path = tmp_path / "test.db"
    initialize_database(database_path)
    analysis_id = create_analysis(database_path, "@TubeCreator", "UC123")
    save_thumbnail_metadata(
        database_path,
        analysis_id,
        [
            {
                "video_id": "video1",
                "title": "Test thumbnail",
                "source_url": "https://example.com/thumb.jpg",
                "cached_path": "data/thumbnails/test.jpg",
                "image_sha256": "abc123",
                "width": 128,
                "height": 72,
                "phash": "0123",
                "dhash": "4567",
                "dominant_colors": [{"hex": "#ff0000", "percentage": 50.0}],
                "color_histogram": [1.0, 0.0],
                "ocr_text": "TEST HEADLINE",
                "ocr_placement": {"available": True, "left": 0.4, "top": 0.3},
                "composition": {"brightness": 0.5},
            }
        ],
    )
    visual_report = {
        "thumbnails_analyzed": 1,
        "pairwise": [],
        "caution": "Descriptive evidence only.",
    }
    save_visual_analysis_result(database_path, analysis_id, visual_report)

    with sqlite3.connect(database_path) as connection:
        thumbnail = connection.execute(
            "SELECT video_id, ocr_text, phash FROM thumbnail_metadata"
        ).fetchone()

    assert thumbnail == ("video1", "TEST HEADLINE", "0123")
    assert load_visual_analysis_result(database_path, analysis_id) == visual_report


def test_database_enforces_foreign_keys_for_analysis_data(tmp_path):
    database_path = tmp_path / "test.db"
    initialize_database(database_path)

    with pytest.raises(sqlite3.IntegrityError):
        save_thumbnail_metadata(
            database_path,
            999,
            [{"video_id": "video1"}],
        )


def test_existing_visual_schema_migrates_thumbnail_fingerprints(tmp_path):
    database_path = tmp_path / "legacy-visual.db"
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE channel_analyses (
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
            CREATE TABLE analysis_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                analysis_id INTEGER NOT NULL UNIQUE,
                result_json TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE thumbnail_metadata (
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
                ocr_text TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(analysis_id, video_id)
            )
            """
        )

    initialize_database(database_path)

    with sqlite3.connect(database_path) as connection:
        result_columns = {
            row[1] for row in connection.execute("PRAGMA table_info(analysis_results)")
        }
        thumbnail_columns = {
            row[1] for row in connection.execute("PRAGMA table_info(thumbnail_metadata)")
        }

    assert "visual_result_json" in result_columns
    assert {
        "color_histogram",
        "ocr_placement_json",
        "composition_json",
    } <= thumbnail_columns


def test_existing_fetched_videos_schema_migrates_metadata_columns(tmp_path):
    database_path = tmp_path / "legacy-videos.db"
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE channel_analyses (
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
            CREATE TABLE fetched_videos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                analysis_id INTEGER,
                video_id TEXT NOT NULL,
                title TEXT NOT NULL,
                description TEXT,
                published_at TEXT,
                thumbnail_url TEXT,
                view_count INTEGER,
                like_count INTEGER,
                comment_count INTEGER
            )
            """
        )

    initialize_database(database_path)

    with sqlite3.connect(database_path) as connection:
        video_columns = {
            row[1] for row in connection.execute("PRAGMA table_info(fetched_videos)")
        }

    assert {
        "tags_json",
        "duration_seconds",
        "is_short",
        "made_for_kids",
        "category_id",
    } <= video_columns

    analysis_id = create_analysis(database_path, "@TubeCreator", "UC123")
    save_videos(
        database_path,
        analysis_id,
        [
            {
                "video_id": "v1",
                "title": "Rich video",
                "tags": ["alpha", "beta"],
                "duration_seconds": 45,
                "is_short": True,
                "made_for_kids": False,
                "category_id": "22",
            }
        ],
    )
    with sqlite3.connect(database_path) as connection:
        row = connection.execute(
            "SELECT tags_json, duration_seconds, is_short, made_for_kids, category_id "
            "FROM fetched_videos WHERE video_id = 'v1'"
        ).fetchone()
    assert row == ('["alpha", "beta"]', 45, 1, 0, "22")
