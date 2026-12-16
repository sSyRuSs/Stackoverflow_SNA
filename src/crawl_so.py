"""Crawl real Stack Overflow questions from Stack Exchange API v2.3 into SQLite."""
import argparse
import html
import json
import os
import time
from datetime import datetime, timezone

import requests

from .storage import connect, count_questions, set_metadata

API_URL = "https://api.stackexchange.com/2.3/questions"

# Chronological slices (2019-2026) so top-voted pages yield >=20,000 high-score/view questions
# within the unauthenticated 300 req/day quota (max 25 pages/slice without API key).
DEFAULT_SLICES = (
    ("2019", "2019-01-01", "2020-01-01"),
    ("2020-H1", "2020-01-01", "2020-07-01"),
    ("2020-H2", "2020-07-01", "2021-01-01"),
    ("2021-H1", "2021-01-01", "2021-07-01"),
    ("2021-H2", "2021-07-01", "2022-01-01"),
    ("2022-H1", "2022-01-01", "2022-07-01"),
    ("2022-H2", "2022-07-01", "2023-01-01"),
    ("2023-H1", "2023-01-01", "2023-07-01"),
    ("2023-H2", "2023-07-01", "2024-01-01"),
    ("2024", "2024-01-01", "2025-01-01"),
    ("2025-2026", "2025-01-01", "2026-12-31"),
)


def _to_unix(date_str):
    dt = datetime.fromisoformat(date_str).replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def _from_unix(ts):
    if ts is None:
        return None
    return datetime.fromtimestamp(int(ts), tz=timezone.utc).isoformat().replace("+00:00", "Z")


class StackOverflowClient:
    def __init__(self, api_key=None, delay=0.35):
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "StackOverflow-SNA-Student-Project/1.0"})
        self.api_key = api_key or os.getenv("SO_API_KEY")
        self.delay = float(delay)
        self.quota_remaining = None
        self.requests_made = 0

    def fetch_page(self, from_ts, to_ts, page=1, pagesize=100, min_score=5):
        params = {
            "site": "stackoverflow",
            "sort": "votes",
            "order": "desc",
            "min": int(min_score),
            "fromdate": int(from_ts),
            "todate": int(to_ts),
            "page": int(page),
            "pagesize": int(pagesize),
        }
        if self.api_key:
            params["key"] = self.api_key

        for attempt in range(4):
            resp = self.session.get(API_URL, params=params, timeout=30)
            self.requests_made += 1
            if resp.status_code == 200:
                data = resp.json()
                self.quota_remaining = data.get("quota_remaining")
                if "backoff" in data:
                    time.sleep(int(data["backoff"]) + 1)
                else:
                    time.sleep(self.delay)
                return data
            if resp.status_code in (400, 429, 502, 503):
                wait = min(30, 3 * (attempt + 1))
                print(f"HTTP {resp.status_code} (attempt {attempt + 1}), sleeping {wait}s...", flush=True)
                time.sleep(wait)
                continue
            resp.raise_for_status()
        raise RuntimeError(f"Failed to fetch Stack Exchange API page={page}")


def save_items(conn, items, slice_label):
    now = datetime.now(timezone.utc).isoformat()
    rows = []
    for item in items:
        qid = item.get("question_id")
        tags = [str(t).strip().lower() for t in (item.get("tags") or []) if str(t).strip()]
        if not qid or not tags:
            continue
        title = html.unescape(str(item.get("title") or f"Question #{qid}")).strip()
        url = str(item.get("link") or f"https://stackoverflow.com/questions/{qid}")
        score = int(item.get("score") or 0)
        views = int(item.get("view_count") or 0)
        answers = int(item.get("answer_count") or 0)
        answered = 1 if item.get("is_answered") else 0
        excerpt = f"Answers: {answers} · {'Answered' if answered else 'Unanswered'}"
        rows.append((
            int(qid),
            title,
            url,
            excerpt,
            tags[0],
            score,
            views,
            answers,
            answered,
            _from_unix(item.get("creation_date")),
            _from_unix(item.get("last_activity_date")),
            json.dumps(sorted(set(tags)), ensure_ascii=False),
            len(set(tags)),
            slice_label,
            now,
        ))
    conn.executemany(
        """
        INSERT INTO questions (
            question_id, title, url, body_excerpt, primary_tag,
            score, view_count, answer_count, is_answered,
            created_at, updated_at, tags_json, tag_count,
            search_slice, collected_at
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        ON CONFLICT(question_id) DO UPDATE SET
            title=excluded.title,
            url=excluded.url,
            body_excerpt=excluded.body_excerpt,
            primary_tag=excluded.primary_tag,
            score=excluded.score,
            view_count=excluded.view_count,
            answer_count=excluded.answer_count,
            is_answered=excluded.is_answered,
            updated_at=excluded.updated_at,
            tags_json=excluded.tags_json,
            tag_count=excluded.tag_count,
            collected_at=excluded.collected_at
        """,
        rows,
    )
    conn.commit()
    return len(rows)


def crawl_slice(client, conn, label, start_date, end_date, *, min_score=5, max_pages=25, target=26000):
    done = conn.execute("SELECT 1 FROM completed_queries WHERE query=?", (label,)).fetchone()
    if done:
        return False
    from_ts, to_ts = _to_unix(start_date), _to_unix(end_date)
    saved_total = 0
    for page in range(1, max_pages + 1):
        if count_questions(conn) >= target:
            return True
        if client.quota_remaining is not None and client.quota_remaining <= 5:
            print(f"Stopping early to preserve API quota (remaining={client.quota_remaining}).", flush=True)
            return True
        data = client.fetch_page(from_ts, to_ts, page=page, pagesize=100, min_score=min_score)
        items = data.get("items") or []
        if not items:
            break
        saved = save_items(conn, items, label)
        saved_total += saved
        if page % 5 == 0 or not data.get("has_more"):
            print(
                f"[{label}] page={page}/{max_pages} +{saved} (slice={saved_total}, "
                f"total={count_questions(conn)}, quota={client.quota_remaining})",
                flush=True,
            )
        if not data.get("has_more"):
            break
        if int(items[-1].get("score") or 0) < min_score:
            break

    conn.execute(
        "INSERT OR REPLACE INTO completed_queries (query, completed_at) VALUES (?,?)",
        (label, datetime.now(timezone.utc).isoformat()),
    )
    conn.commit()
    return True


def main():
    ap = argparse.ArgumentParser(description="Crawl Stack Overflow questions via Stack Exchange API v2.3")
    ap.add_argument("--db", default="data/stackoverflow.db")
    ap.add_argument("--target", type=int, default=26000)
    ap.add_argument("--min-score", type=int, default=5)
    ap.add_argument("--max-pages", type=int, default=25, help="Max pages per time slice (25 without API key)")
    ap.add_argument("--key", default=None, help="Optional Stack Exchange API key (or set SO_API_KEY)")
    ap.add_argument("--delay", type=float, default=0.35)
    args = ap.parse_args()

    conn = connect(args.db)
    set_metadata(conn, "source", "stackoverflow_api")
    set_metadata(conn, "sampling", {
        "api": API_URL,
        "site": "stackoverflow",
        "sort": "votes",
        "order": "desc",
        "min_score": args.min_score,
        "max_pages_per_slice": args.max_pages,
        "slices": [s[0] for s in DEFAULT_SLICES],
        "note": "Chronological top-voted slices (2019-2026); high-score bias, not uniform random sample.",
    })
    client = StackOverflowClient(api_key=args.key, delay=args.delay)
    for label, start_date, end_date in DEFAULT_SLICES:
        if count_questions(conn) >= args.target:
            break
        if client.quota_remaining is not None and client.quota_remaining <= 5:
            break
        crawl_slice(
            client, conn, label, start_date, end_date,
            min_score=args.min_score, max_pages=args.max_pages, target=args.target,
        )
    total = count_questions(conn)
    conn.close()
    print(f"Done. Stored {total:,} Stack Overflow questions in {args.db} (requests={client.requests_made}, quota_left={client.quota_remaining})", flush=True)


if __name__ == "__main__":
    main()
