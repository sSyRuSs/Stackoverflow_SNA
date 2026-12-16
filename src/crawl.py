"""Collect public GitHub repository metadata and repository–topic pairs.

Example: python -m src.crawl --target 25000 --db data/github.db
Resumable; no secret is written to the data files.
"""
import argparse
import json
import os
import time
from datetime import date, datetime, timedelta, timezone

import requests

from .storage import connect, count_repos, get_metadata, set_metadata

SEED_TOPICS = [
    "machine-learning", "deep-learning", "artificial-intelligence",
    "llm", "natural-language-processing", "data-science", "react",
    "vue", "web-development", "devops", "kubernetes", "cloud-native",
    "cybersecurity", "computer-vision", "backend", "flutter",
]


class GitHubClient:
    def __init__(self, token, delay=2.4, max_retries=7):
        if not token:
            raise ValueError("GITHUB_TOKEN is required. Never put credentials in source code.")
        self.session = requests.Session()
        self.session.headers.update({
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2026-03-10",
            "User-Agent": "University-SNA-RepoTopic-Research",
        })
        self.delay = delay
        self.max_retries = max_retries
        self.last_request_at = 0.0

    def _request(self, url, params, delay):
        for attempt in range(self.max_retries):
            elapsed = time.monotonic() - self.last_request_at
            if elapsed < delay:
                time.sleep(delay - elapsed)
            self.last_request_at = time.monotonic()
            try:
                response = self.session.get(url, params=params, timeout=45)
            except requests.RequestException as error:
                pause = min(120, 2 ** (attempt + 1))
                print(f"Network error {error}: retry in {pause}s", flush=True)
                time.sleep(pause)
                continue
            if response.status_code == 200:
                return response.json()
            if response.status_code == 404:
                return None
            if response.status_code == 401:
                raise RuntimeError("GitHub token invalid or expired (HTTP 401)")
            if response.status_code in (403, 429):
                remaining = response.headers.get("X-RateLimit-Remaining")
                retry_after = response.headers.get("Retry-After")
                if retry_after:
                    pause = max(1, float(retry_after) + 2)
                elif remaining == "0":
                    reset_at = int(response.headers.get("X-RateLimit-Reset", time.time() + 65))
                    pause = max(2, reset_at - time.time() + 3)
                elif "rate limit" in response.text.lower() or "abuse" in response.text.lower():
                    pause = 60 * (2 ** attempt)
                else:
                    raise RuntimeError(f"HTTP {response.status_code}: {response.text[:300]}")
                print(f"API limit: waiting {pause:.0f}s (attempt {attempt + 1})", flush=True)
                time.sleep(pause)
                continue
            if response.status_code >= 500:
                time.sleep(min(90, 3 * (2 ** attempt)))
                continue
            raise RuntimeError(f"GitHub HTTP {response.status_code}: {response.text[:350]}")
        raise RuntimeError("GitHub API retries exhausted. Re-run to resume checkpoint.")

    def search(self, query, page=1):
        return self._request("https://api.github.com/search/repositories", {
            "q": query, "per_page": 100, "page": page,
            "sort": "stars", "order": "desc",
        }, self.delay)

    def fetch_topics(self, full_name):
        # Some Search API responses may omit `topics`; the dedicated endpoint
        # is a safe and correct fallback, but uses the separate CORE budget.
        from urllib.parse import quote
        owner, name = full_name.split("/", 1)
        url = ("https://api.github.com/repos/"
               f"{quote(owner, safe='')}/{quote(name, safe='')}/topics")
        result = self._request(url, None, 0.75)
        return result.get("names", []) if result is not None else []


def save_repo(conn, repo, seed):
    topics = repo.get("topics") or []
    if not isinstance(topics, list):
        topics = []
    topics = sorted(set(str(t).lower().strip() for t in topics if isinstance(t, str) and t.strip()))
    conn.execute("""
        INSERT INTO repositories
        (repo_id,full_name,html_url,description,language,stars,forks,created_at,
         updated_at,topics_json,topic_count,search_topic,collected_at)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
        ON CONFLICT(repo_id) DO UPDATE SET
          full_name=excluded.full_name,
          html_url=excluded.html_url,
          topics_json=CASE WHEN excluded.topic_count >= repositories.topic_count
                          THEN excluded.topics_json ELSE repositories.topics_json END,
          topic_count=MAX(repositories.topic_count, excluded.topic_count),
          stars=excluded.stars, forks=excluded.forks, updated_at=excluded.updated_at
    """, (
        repo["id"], repo["full_name"], repo.get("html_url", ""),
        repo.get("description"), repo.get("language"),
        int(repo.get("stargazers_count") or 0), int(repo.get("forks_count") or 0),
        repo.get("created_at"), repo.get("updated_at"),
        json.dumps(topics, ensure_ascii=False), len(topics), seed,
        datetime.now(timezone.utc).isoformat(),
    ))


def query_string(topic, start, end, min_stars, max_stars):
    return (f"topic:{topic} fork:false archived:false "
            f"created:{start.isoformat()}..{end.isoformat()} "
            f"stars:{min_stars}..{max_stars}")


def scan_shard(client, conn, topic, start, end, low, high, target, depth=0):
    if count_repos(conn) >= target:
        return True
    query = query_string(topic, start, end, low, high)
    if conn.execute("SELECT 1 FROM completed_queries WHERE query=?", (query,)).fetchone():
        return False
    body = client.search(query, page=1)
    count = body.get("total_count", 0)
    if count > 1000:
        if start < end:
            midpoint = start + timedelta(days=(end - start).days // 2)
            if scan_shard(client, conn, topic, start, midpoint, low, high, target, depth + 1):
                return True
            return scan_shard(client, conn, topic, midpoint + timedelta(days=1), end,
                              low, high, target, depth + 1)
        if low < high:
            midpoint = (low + high) // 2
            if scan_shard(client, conn, topic, start, end, low, midpoint, target, depth + 1):
                return True
            return scan_shard(client, conn, topic, start, end, midpoint + 1, high,
                              target, depth + 1)
        print(f"WARNING: unsplittable 1-day/1-star shard ({count} matches): {query}")
        # Keep the 1000 accessible results; flag incompleteness in logs.
    if body.get("incomplete_results"):
        print("WARNING: GitHub reports incomplete_results for", query, flush=True)
    pages = min(10, (min(count, 1000) + 99) // 100)
    for page in range(1, pages + 1):
        payload = body if page == 1 else client.search(query, page=page)
        items = payload.get("items", [])
        for repo in items:
            if "id" not in repo or "full_name" not in repo:
                continue
            if not isinstance(repo.get("topics"), list) or not repo["topics"]:
                repo["topics"] = client.fetch_topics(repo["full_name"])
            save_repo(conn, repo, topic)
        conn.commit()  # durable per page; safe to rerun and deduplicate
        total = count_repos(conn)
        print(f"{topic:26s} {start}..{end} page={page} repos={total:,}/{target:,}", flush=True)
        if total >= target:
            return True
        if len(items) < 100:
            break
    conn.execute(
        "INSERT OR IGNORE INTO completed_queries VALUES (?, ?)",
        (query, datetime.now(timezone.utc).isoformat()),
    )
    conn.commit()
    return False


def main():
    ap = argparse.ArgumentParser(description="GitHub Repository Topic SNA crawler")
    ap.add_argument("--db", default="data/github.db")
    ap.add_argument("--target", type=int, default=25000, help="Unique repositories WITH topics")
    ap.add_argument("--start", default="2018-01-01")
    ap.add_argument("--end", default=date.today().isoformat())
    ap.add_argument("--min-stars", type=int, default=5)
    ap.add_argument("--topics", nargs="+", default=SEED_TOPICS)
    ap.add_argument("--delay", type=float, default=2.4, help="seconds between search requests")
    args = ap.parse_args()
    start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
    if args.target <= 0 or args.min_stars < 0 or start > end:
        ap.error("Invalid target, stars or date range")
    conn = connect(args.db)
    if get_metadata(conn, "source") == "synthetic":
        raise RuntimeError("Do not crawl into demo DB. Use a separate --db path.")
    set_metadata(conn, "source", "github_api")
    set_metadata(conn, "sampling", {
        "seed_topics": args.topics, "start": args.start, "end": args.end,
        "minimum_stars": args.min_stars,
        "method": "topic-based stratified discovery; recursive created-date shard splitting; sorted by stars",
        "limitations": "not a random sample of all GitHub repositories",
    })
    client = GitHubClient(os.getenv("GITHUB_TOKEN"), delay=args.delay)
    # Pass 1: discover a minimum share from every seed topic instead of allowing
    # a single large category (e.g. machine-learning) to dominate the dataset.
    quota = max(1, args.target // max(1, len(args.topics)))
    for topic in args.topics:
        goal = min(args.target, count_repos(conn) + quota)
        print(f"[Balanced sampling] {topic}: aim for {goal:,} cumulative repos", flush=True)
        scan_shard(client, conn, topic, start, end, args.min_stars, 2_000_000, goal)
        if count_repos(conn) >= args.target:
            break
    # Pass 2: fill the requested total if seeds overlap or a category is small.
    if count_repos(conn) < args.target:
        print("[Fill pass] Continue the completed/partial partitions until target", flush=True)
        for topic in args.topics:
            if scan_shard(client, conn, topic, start, end, args.min_stars, 2_000_000, args.target):
                break
    total = count_repos(conn)
    print(f"FINISHED: {total:,} repositories with topics in {args.db}")
    if total < args.target:
        print("TARGET NOT MET. Expand --topics or --start and rerun; completed shards are skipped.")
    conn.close()


if __name__ == "__main__":
    main()
