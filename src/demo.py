"""Synthetic small dataset for smoke tests and UI demo. NOT scraped Stack Overflow data."""
import argparse
import json
import random
from datetime import datetime, timezone

from .storage import connect, set_metadata

GROUPS = {
    "AI/ML": ["python", "machine-learning", "deep-learning", "pytorch", "tensorflow", "nlp", "pandas", "scikit-learn", "numpy"],
    "Frontend": ["javascript", "typescript", "reactjs", "next.js", "vue.js", "node.js", "css", "html", "webpack"],
    "Backend/.NET": ["c#", ".net", "asp.net-core", "entity-framework", "sql-server", "docker", "kubernetes", "microservices", "rest"],
    "Systems/Mobile": ["c++", "rust", "go", "flutter", "dart", "android", "ios", "swift", "kotlin"],
}


def generate(db, count=480):
    rng = random.Random(42)
    conn = connect(db)
    if conn.execute("SELECT COUNT(*) FROM questions").fetchone()[0]:
        raise RuntimeError("Demo destination already has questions. Choose a fresh --db path.")
    group_names = list(GROUPS)
    years = [2020, 2021, 2022, 2023, 2024, 2025]
    for idx in range(count):
        group_name = group_names[idx % len(group_names)]
        group = GROUPS[group_name]
        picked = rng.sample(group, rng.randint(2, 4))
        if rng.random() < 0.22:
            other = GROUPS[group_names[(idx + 1) % len(group_names)]]
            picked += rng.sample(other, rng.randint(1, 2))
        tags = sorted(set(picked))[:5]
        qid = idx + 1
        yr = years[idx % len(years)]
        answers = rng.randint(1, 8)
        conn.execute(
            """
            INSERT INTO questions (
                question_id, title, url, body_excerpt, primary_tag,
                score, view_count, answer_count, is_answered,
                created_at, updated_at, tags_json, tag_count,
                search_slice, collected_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                qid,
                f"How to optimize {tags[0]} with {tags[-1]} in {group_name} (#{qid})",
                f"https://example.invalid/synthetic/questions/{qid}",
                f"Answers: {answers} · Answered (SYNTHETIC DEMO)",
                tags[0],
                rng.randint(5, 800),
                rng.randint(500, 90000),
                answers,
                1,
                f"{yr}-06-15T00:00:00Z",
                f"{yr}-08-01T00:00:00Z",
                json.dumps(tags),
                len(tags),
                "synthetic",
                datetime.now(timezone.utc).isoformat(),
            ),
        )
    conn.commit()
    set_metadata(conn, "source", "synthetic")
    set_metadata(conn, "sampling", {"note": "Deterministic synthetic demonstration; NOT Stack Overflow measurements"})
    conn.close()
    print(f"Generated {count} synthetic questions in {db} (DEMO ONLY)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/demo/stackoverflow.db")
    ap.add_argument("--questions", type=int, default=480)
    args = ap.parse_args()
    generate(args.db, args.questions)


if __name__ == "__main__":
    main()
