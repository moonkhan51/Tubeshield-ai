import sqlite3

from modules.database import initialize_database


def test_initialize_database_creates_channel_analyses_table(tmp_path):
    database_path = tmp_path / "test.db"

    initialize_database(database_path)
    initialize_database(database_path)

    with sqlite3.connect(database_path) as connection:
        table = connection.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table' AND name = 'channel_analyses'
            """
        ).fetchone()

    assert table == ("channel_analyses",)
