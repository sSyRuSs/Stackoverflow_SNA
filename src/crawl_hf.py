"""Collect Hugging Face Hub Models <-> Tags metadata into SQLite."""
import argparse
import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

from .storage import connect, count_repos, get_metadata, set_metadata

API_BASE = "https://huggingface.co/api/models"
EXPAND_FIELDS = ("tags", "likes", "downloads", "createdAt", "lastModified", "pipeline_tag", "library_name")
NEXT_LINK_RE = re.compile(r'<([^>]+)>;\s*rel="next"')


def model_int_id(model_id: str) -> int:
    """Deterministic 63-bit positive integer ID from Hugging Face modelId."""
    digest = hashlib.sha256(model_id.encode("utf-8")).digest()[:8]
    return int.from_bytes(digest, "big") & ((1 << 63) - 1)


def build_initial_url(sort: str = "downloads", limit: int = 1000) -> str:
    params = [("sort", sort), ("direction", "-1"), ("limit", str(limit))]
    params.extend(("expand[]", field) for field in EXPAND_FIELDS)
    return f"{API_BASE}?{urllib.parse.urlencode(params)}"


def fetch_page(url: str, token: str | None = None, timeout: int = 45, max_retries: int = 5):
    headers = {"User-Agent": "hf-model-tag-sna/1.0", "Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    for attempt in range(max_retries):
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                link_header = resp.headers.get("Link") or ""
                match = NEXT_LINK_RE.search(link_header)
                next_url = match.group(1) if match else None
                return body, next_url
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as err:
            if attempt == max_retries - 1:
                raise
            wait = min(30.0, 2.0 ** (attempt + 1))
            if isinstance(err, urllib.error.HTTPError) and err.code == 429:
                retry_after = err.headers.get("Retry-After")
                if retry_after and retry_after.isdigit():
                    wait = max(wait, float(retry_after))
            print(f"[WARN] Request failed ({err}); retrying in {wait:.1f}s...", flush=True)
            time.sleep(wait)
    return [], None


def save_models(conn, items: list[dict], sort_key: str) -> int:
    now = datetime.now(timezone.utc).isoformat()
    rows = []
    for item in items:
        model_id = (item.get("id") or "").strip()
        if not model_id:
            continue
        tags = [t for t in (item.get("tags") or []) if isinstance(t, str)]
        pipeline = (item.get("pipeline_tag") or "").strip()
        library = (item.get("library_name") or "").strip()
        category = pipeline or library or "Unknown"
        desc_parts = []
        if pipeline:
            desc_parts.append(f"Pipeline: {pipeline}")
        if library:
            desc_parts.append(f"Library: {library}")
        rows.append((
            model_int_id(model_id),
            model_id,
            f"https://huggingface.co/{model_id}",
            " | ".join(desc_parts),
            category,
            max(0, int(item.get("likes") or 0)),
            max(0, int(item.get("downloads") or 0)),
            item.get("createdAt") or "",
            item.get("lastModified") or "",
            json.dumps(tags, ensure_ascii=False),
            len(tags),
            sort_key,
            now,
        ))
    conn.executemany("""
        INSERT INTO repositories (
            repo_id, full_name, html_url, description, language, stars, forks,
            created_at, updated_at, topics_json, topic_count, search_topic, collected_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(repo_id) DO UPDATE SET
            full_name=excluded.full_name,
            html_url=excluded.html_url,
            description=excluded.description,
            language=excluded.language,
            stars=excluded.stars,
            forks=excluded.forks,
            created_at=excluded.created_at,
            updated_at=excluded.updated_at,
            topics_json=excluded.topics_json,
            topic_count=excluded.topic_count,
            search_topic=excluded.search_topic,
            collected_at=excluded.collected_at
    """, rows)
    conn.commit()
    return len(rows)


def crawl_huggingface(db_path: str, target: int = 40000, sort: str = "downloads",
                      page_size: int = 1000, delay: float = 0.35, token: str | None = None,
                      reset_cursor: bool = False):
    conn = connect(db_path)
    set_metadata(conn, "source", "huggingface_api")
    set_metadata(conn, "sampling", {
        "platform": "Hugging Face Hub",
        "endpoint": API_BASE,
        "sort": sort,
        "direction": "desc",
        "target_raw_models": int(target),
        "page_size": int(page_size),
        "started_at_utc": get_metadata(conn, "sampling", {}).get("started_at_utc")
        or datetime.now(timezone.utc).isoformat(),
    })

    url = None if reset_cursor else get_metadata(conn, "hf_next_url")
    if not url:
        url = build_initial_url(sort=sort, limit=page_size)

    total = count_repos(conn)
    pages = 0
    print(f"[INFO] Starting Hugging Face crawl into {db_path} (existing={total:,}, target={target:,})", flush=True)
    while url and total < target:
        items, next_url = fetch_page(url, token=token)
        if not items:
            break
        saved = save_models(conn, items, sort)
        pages += 1
        total = count_repos(conn)
        set_metadata(conn, "hf_next_url", next_url or "")
        min_dl = min(int(it.get("downloads") or 0) for it in items)
        min_likes = min(int(it.get("likes") or 0) for it in items)
        print(f"[INFO] Page {pages}: +{saved} models | total={total:,}/{target:,} | min_dl={min_dl:,} | min_likes={min_likes}", flush=True)
        url = next_url
        if url and total < target and delay > 0:
            time.sleep(delay)

    sampling = get_metadata(conn, "sampling", {})
    sampling["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    sampling["collected_models"] = int(total)
    set_metadata(conn, "sampling", sampling)
    conn.close()
    print(f"[DONE] Collected {total:,} Hugging Face models in {db_path}", flush=True)
    return total


def main():
    import os
    ap = argparse.ArgumentParser(description="Crawl Hugging Face Hub models & tags into SQLite")
    ap.add_argument("--db", default="data/huggingface.db")
    ap.add_argument("--target", type=int, default=40000)
    ap.add_argument("--sort", default="downloads", choices=["downloads", "likes", "lastModified"])
    ap.add_argument("--page-size", type=int, default=1000)
    ap.add_argument("--delay", type=float, default=0.35)
    ap.add_argument("--reset-cursor", action="store_true")
    args = ap.parse_args()
    crawl_huggingface(
        db_path=args.db,
        target=args.target,
        sort=args.sort,
        page_size=args.page_size,
        delay=args.delay,
        token=os.environ.get("HF_TOKEN"),
        reset_cursor=args.reset_cursor,
    )


if __name__ == "__main__":
    main()
