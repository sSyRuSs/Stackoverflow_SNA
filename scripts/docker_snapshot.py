"""Copy the crawler database into a portable SQLite snapshot for Docker."""
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    data = Path(__file__).resolve().parents[1] / "data"
    source = data / "stackoverflow.db"
    output = data / "docker-input"
    output.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=data) as temporary:
        snapshot = Path(temporary) / "stackoverflow.db"
        with (
            closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as original,
            closing(sqlite3.connect(snapshot)) as copy,
        ):
            original.backup(copy)
            copy.execute("PRAGMA journal_mode=DELETE")
            count = copy.execute("SELECT COUNT(*) FROM questions").fetchone()[0]
            if not count:
                raise RuntimeError("data/stackoverflow.db has no questions")
        snapshot.replace(output / "stackoverflow.db")
    print(f"Docker snapshot: {count:,} questions")


if __name__ == "__main__":
    main()
