"""Fetch public repository maintenance, documentation and CI signals on demand."""
import re
from datetime import datetime, timezone

import requests


def _github_json(session, endpoint, *, params=None):
    try:
        response = session.get(
            f"https://api.github.com{endpoint}", params=params, timeout=(3, 6),
            allow_redirects=False,
        )
        if response.status_code == 403 or response.status_code == 429:
            if response.headers.get("X-RateLimit-Remaining") == "0" or response.status_code == 429:
                return None, "GitHub đang giới hạn lượt gọi."
        if response.status_code != 200:
            return None, f"GitHub trả HTTP {response.status_code}."
        return response.json(), None
    except (requests.RequestException, ValueError):
        return None, "Không đọc được phản hồi từ GitHub."


def inspect_repository(full_name):
    if not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_.-]+", full_name) or full_name.split("/")[1] in {".", ".."}:
        raise ValueError("Tên repository GitHub không hợp lệ.")
    endpoint = f"/repos/{full_name}"
    signals = {"repository": full_name, "errors": {}}
    with requests.Session() as session:
        session.headers.update({
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        })
        metadata, error = _github_json(session, endpoint)
        if error:
            signals["errors"]["Thông tin repo"] = error
        else:
            signals.update(pushed_at=metadata.get("pushed_at"), archived=metadata.get("archived"),
                           default_branch=metadata.get("default_branch"))
            branch = signals["default_branch"]
            if branch:
                workflows, error = _github_json(
                    session, endpoint + "/actions/runs",
                    params={"branch": branch, "event": "push", "status": "completed", "per_page": 10},
                )
                if error:
                    signals["errors"]["GitHub Actions"] = error
                else:
                    runs = workflows.get("workflow_runs", [])
                    signals["workflow_count"] = len(runs)
                    signals["workflow_successes"] = sum(run.get("conclusion") == "success" for run in runs)
            profile, error = _github_json(session, endpoint + "/community/profile")
            if error:
                signals["errors"]["Hồ sơ cộng đồng"] = error
            else:
                signals["health_percentage"] = profile.get("health_percentage")
                files = profile.get("files") or {}
                signals["files"] = {
                    key: bool(files[key]) for key in ("readme", "contributing", "license") if key in files
                }
    signals["checked_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return signals
