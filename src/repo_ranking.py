"""Rank Stack Overflow questions within a tag or an existing tag community."""
import networkx as nx
import numpy as np


METHODS = {
    "topsis": "TOPSIS · điểm tổng hợp",
    "rrf": "RRF · kết hợp thứ hạng",
    "pagerank": "PageRank cá nhân hóa",
    "hits": "HITS · điểm hub toàn mạng",
    "score": "Score (Upvote)",
    "view_count": "Lượt xem",
}


def rrf_scores(frame, columns, k=60):
    """Reciprocal Rank Fusion across multiple criteria (robust to score/view outliers)."""
    total = np.zeros(len(frame), dtype=float)
    for col in columns:
        ranks = frame[col].fillna(0).rank(method="min", ascending=False).to_numpy(dtype=float)
        total += 1.0 / (k + ranks)
    return total


def topsis(values, weights):
    """Return closeness to the observed ideal for benefit criteria."""
    if len(values) == 1:
        return np.ones(1)
    norms = np.linalg.norm(values, axis=0)
    weighted = values / np.where(norms > 0, norms, 1) * weights
    best = np.linalg.norm(weighted - weighted.max(axis=0), axis=1)
    worst = np.linalg.norm(weighted - weighted.min(axis=0), axis=1)
    total = best + worst
    return np.divide(worst, total, out=np.full(len(values), 0.5), where=total > 0)


def rank_repositories(questions, edges, hubs, focus_topics, members=None):
    """Compute scores on the induced question-tag graph of eligible candidates."""
    focus = set(focus_topics)
    if not focus:
        return questions.iloc[:0].copy()
    if members is None:
        candidate_ids = edges.loc[edges.tag.isin(focus), "question_id"]
    else:
        candidate_ids = members
    result = questions.loc[questions.question_id.isin(candidate_ids)].copy()
    if result.empty:
        return result
    links = edges.loc[edges.question_id.isin(result.question_id), ["question_id", "tag"]].drop_duplicates()
    graph = nx.Graph()
    graph.add_edges_from(
        (("q", qid), ("tag", tag)) for qid, tag in links.itertuples(index=False, name=None)
    )
    restart = {("tag", tag): 1.0 for tag in focus if ("tag", tag) in graph}
    scores = nx.pagerank(graph, alpha=0.85, personalization=restart, max_iter=250,
                         tol=1e-9 / max(1, len(graph))) if restart else {}
    result["pagerank"] = result.question_id.map(lambda qid: scores.get(("q", qid), 0.0))
    result["hits"] = result.question_id.map(hubs.set_index("question_id").hub_score)
    totals = links.groupby("question_id").size()
    matched = links.loc[links.tag.isin(focus)].groupby("question_id").size()
    result["focus_tags"] = result.question_id.map(matched).fillna(0).astype(int)
    result["relevance"] = result["focus_tags"] / result.question_id.map(totals).fillna(1)

    criteria = [result.pagerank, np.log1p(result.score.clip(lower=0)), np.log1p(result.view_count.clip(lower=0))]
    weights = [0.50, 0.30, 0.20]
    if members is not None:
        criteria.insert(0, result.relevance)
        weights = [0.35, 0.35, 0.20, 0.10]
    result["topsis"] = topsis(np.column_stack(criteria), np.asarray(weights))
    rrf_cols = ["pagerank", "hits", "score", "view_count"]
    if members is not None:
        rrf_cols.insert(0, "relevance")
    result["rrf"] = rrf_scores(result, rrf_cols)
    return result
