"""Clean Stack Overflow Question-Tag data and export verifiable CSV datasets."""
import argparse
import html
import json
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .storage import get_metadata

# Allow Stack Overflow tech tags such as c#, c++, .net, asp.net, node.js, vue.js, python, r, c, go.
TAG_RE = re.compile(r"^[a-z0-9.][a-z0-9.+#-]{0,49}$")
MIN_SCORE = 5
MIN_VIEWS = 500
EXCLUDED_TAG = None


def read_question_snapshot(database):
    path = Path(database).resolve()
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as conn:
        conn.execute("BEGIN")
        raw = pd.read_sql_query("SELECT * FROM questions ORDER BY question_id", conn)
        return raw, get_metadata(conn, "source", "unknown"), get_metadata(conn, "sampling", {})


def clean_tags(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return []
    if not isinstance(value, list):
        return []
    return sorted({
        tag for item in value if isinstance(item, str)
        if (tag := item.strip().lower())
        and TAG_RE.fullmatch(tag)
        and (EXCLUDED_TAG is None or tag != EXCLUDED_TAG)
    })


def filter_questions(questions):
    """Apply identical cleaning filters to CSV exports and the live explorer."""
    raw_count = len(questions)
    questions = questions.drop_duplicates("question_id").copy()
    removed = {"duplicate_question_id": raw_count - len(questions)}
    if "title" in questions.columns:
        questions["title"] = (
            questions["title"].fillna("").astype(str)
            .map(lambda s: html.unescape(s).replace("\xa0", " ").replace("&nbsp;", " ").strip())
        )
    if "body_excerpt" in questions.columns:
        questions["body_excerpt"] = (
            questions["body_excerpt"].fillna("").astype(str)
            .str.replace("Answers:", "Câu trả lời:", regex=False)
            .str.replace("· Answered", "· Đã có lời giải", regex=False)
            .str.replace("· Unanswered", "· Chưa có lời giải", regex=False)
        )
    questions["tags"] = questions["tags_json"].map(clean_tags)
    if "primary_tag" not in questions.columns:
        questions["primary_tag"] = questions["tags"].map(lambda t: t[0] if t else "Unknown")
    questions["primary_tag"] = questions["primary_tag"].fillna("Unknown").astype(str).str.strip().replace("", "Unknown")
    for column in ("score", "view_count"):
        questions[column] = pd.to_numeric(questions[column], errors="coerce").fillna(0).clip(lower=0).astype(int)
    if "answer_count" in questions.columns:
        questions["answer_count"] = pd.to_numeric(questions["answer_count"], errors="coerce").fillna(0).clip(lower=0).astype(int)
    else:
        questions["answer_count"] = 0
    for reason, reject in (
        ("no_valid_tags", lambda rows: ~rows["tags"].map(bool).astype(bool)),
        ("below_min_score", lambda rows: rows["score"] < MIN_SCORE),
        ("below_min_views", lambda rows: rows["view_count"] < MIN_VIEWS),
    ):
        mask = reject(questions)
        removed[reason] = int(mask.sum())
        questions = questions.loc[~mask].copy()
    questions["tag_count"] = questions["tags"].map(len)
    return questions, removed


def transform(questions, *, audit=None):
    """Return cleaned question records and unique question-tag edges."""
    questions, removed = filter_questions(questions)
    if audit is not None:
        audit.update(removed)
    pairs = [
        (row.question_id, row.title, tag)
        for row in questions.itertuples()
        for tag in row.tags
    ]
    edges = pd.DataFrame(pairs, columns=["question_id", "title", "tag"])
    edges = edges.drop_duplicates(["question_id", "tag"])
    questions["tags"] = questions["tags"].map(lambda value: ";".join(value))
    return questions.drop(columns="tags_json"), edges


def main():
    ap = argparse.ArgumentParser(description="Clean Stack Overflow Question-Tag dataset")
    ap.add_argument("--db", default="data/stackoverflow.db")
    ap.add_argument("--out", default="data/processed")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    raw, source, sampling = read_question_snapshot(args.db)
    if raw.empty:
        raise RuntimeError("No questions in DB. Run src.crawl_so or synthetic demo first.")
    removed = {}
    questions, edges = transform(raw, audit=removed)
    raw.to_csv(out / "raw_questions.csv", index=False)
    questions.to_csv(out / "questions.csv", index=False)
    edges.to_csv(out / "question_tags.csv", index=False)
    (
        edges.groupby("tag").question_id.nunique().sort_values(ascending=False)
        .rename("question_count").reset_index().to_csv(out / "tag_frequency.csv", index=False)
    )
    manifest = {
        "source": source,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_question_count": int(len(raw)),
        "clean_question_count": int(len(questions)),
        "question_tag_records": int(len(edges)),
        "unique_tags": int(edges.tag.nunique()),
        "minimum_20000_questions_met": bool(len(questions) >= 20000),
        "cleaning": {
            "tag_regex": TAG_RE.pattern,
            "excluded_tag": EXCLUDED_TAG,
            "min_score": MIN_SCORE,
            "min_views": MIN_VIEWS,
            "removed_by_step": removed,
        },
        "sampling": sampling,
        "schema": {
            "questions.csv": "one row per unique Stack Overflow question with nonempty cleaned tags",
            "question_tags.csv": "one row per distinct question-tag link",
            "raw_questions.csv": "API metadata as returned/normalized by crawler",
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    if source == "synthetic":
        print("WARNING: DEMO ONLY; synthetic data is not evidence of Stack Overflow API crawling.")
    if len(questions) < 20000:
        print("WARNING: Dataset has fewer than 20,000 questions; course minimum NOT YET MET.")


if __name__ == "__main__":
    main()
