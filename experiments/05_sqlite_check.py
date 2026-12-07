import sqlite3
from contextlib import closing

with closing(
    sqlite3.connect("data/checkpoints.db")
) as connection:

    tables = connection.execute("""
        SELECT name
        FROM sqlite_master
        WHERE type = 'table'
    """).fetchall()

    print(tables)

    for row in connection.execute(
        "PRAGMA table_info(checkpoints)"
    ):
        print(row)