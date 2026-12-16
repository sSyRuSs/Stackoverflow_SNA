"""Temporal Link Prediction and Dynamic Network Evolution on Topic-Topic graphs."""
from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import rankdata

LP_METHODS = (
    "adamic_adar",
    "resource_allocation",
    "jaccard",
    "common_neighbors",
    "preferential_attachment",
)

DEFAULT_PERIODS = (
    ("2018-2020", 2018, 2020),
    ("2021-2022", 2021, 2022),
    ("2023-2024", 2023, 2024),
    ("2025-2026", 2025, 2026),
)


def roc_auc_score_fast(y_true, y_score):
    """Exact ROC-AUC via Mann-Whitney U rank sum (handles ties, no sklearn needed)."""
    y_true = np.asarray(y_true, dtype=bool)
    y_score = np.asarray(y_score, dtype=float)
    n_pos = int(y_true.sum())
    n_neg = int(len(y_true) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(y_score)
    return float((ranks[y_true].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def precision_at_k(y_true, y_score, k):
    """Precision among top-k scored pairs (deterministic tie-break by pair order)."""
    if len(y_true) == 0 or k <= 0:
        return 0.0
    k_eff = min(int(k), len(y_true))
    order = np.argsort(-np.asarray(y_score, dtype=float), kind="stable")[:k_eff]
    return float(np.asarray(y_true, dtype=bool)[order].mean())


def score_non_edges(G, pairs):
    """Compute classic structural link-prediction scores for candidate (u, v) pairs."""
    if not pairs:
        return pd.DataFrame(columns=["topic_a", "topic_b", *LP_METHODS])
    aa = [score for _, _, score in nx.adamic_adar_index(G, pairs)]
    ra = [score for _, _, score in nx.resource_allocation_index(G, pairs)]
    jc = [score for _, _, score in nx.jaccard_coefficient(G, pairs)]
    pa = [score for _, _, score in nx.preferential_attachment(G, pairs)]
    cn = [sum(1 for _ in nx.common_neighbors(G, u, v)) for u, v in pairs]
    return pd.DataFrame({
        "topic_a": [u for u, _ in pairs],
        "topic_b": [v for _, v in pairs],
        "adamic_adar": aa,
        "resource_allocation": ra,
        "jaccard": jc,
        "common_neighbors": cn,
        "preferential_attachment": pa,
    })


def _extract_repo_years(questions):
    if "created_at" not in questions.columns:
        return pd.Series(dtype="Int64")
    years = pd.to_datetime(questions["created_at"], errors="coerce").dt.year.astype("Int64")
    return pd.Series(years.to_numpy(), index=questions["question_id"])


def _choose_cutoff_year(year_series):
    valid = year_series.dropna()
    if valid.empty:
        return None
    counts = valid.value_counts().sort_index()
    if len(counts) < 2:
        return None
    if 2023 in counts.index and counts.index.min() <= 2023 < counts.index.max():
        return 2023
    cum = counts.cumsum() / counts.sum()
    candidates = cum[cum >= 0.75].index
    chosen = int(candidates[0]) if len(candidates) else int(counts.index[-2])
    if chosen >= int(counts.index.max()):
        chosen = int(counts.index[-2])
    return chosen


def run_link_prediction(
    edges,
    repos,
    G_full,
    topic_graph_fn,
    membership=None,
    min_frequency=12,
    max_topics=250,
    min_shared=3,
    min_jaccard=0.015,
    cutoff_year=None,
    top_k=50,
):
    """Evaluate link prediction via temporal holdout and predict top new topic links."""
    repo_years = _extract_repo_years(repos)
    if cutoff_year is None:
        cutoff_year = _choose_cutoff_year(repo_years)

    eval_rows = []
    train_nodes, train_edges, common_count, pos_count, neg_count = 0, 0, 0, 0, 0

    if cutoff_year is not None and not repo_years.empty:
        train_ids = set(repo_years[repo_years <= cutoff_year].index)
        train_slice = edges[edges["question_id"].isin(train_ids)]
        if not train_slice.empty:
            G_train = topic_graph_fn(train_slice, min_frequency, max_topics, min_shared, min_jaccard)
            train_nodes = G_train.number_of_nodes()
            train_edges = G_train.number_of_edges()
            common = sorted(set(G_train.nodes()) & set(G_full.nodes()))
            common_count = len(common)
            cand_pairs = [(u, v) for u, v in combinations(common, 2) if not G_train.has_edge(u, v)]
            if cand_pairs:
                y_true = np.array([G_full.has_edge(u, v) for u, v in cand_pairs], dtype=bool)
                pos_count = int(y_true.sum())
                neg_count = int(len(y_true) - pos_count)
                if pos_count > 0 and neg_count > 0:
                    scored = score_non_edges(G_train, cand_pairs)
                    for method in LP_METHODS:
                        vals = scored[method].to_numpy(dtype=float)
                        eval_rows.append({
                            "method": method,
                            "roc_auc": round(roc_auc_score_fast(y_true, vals), 5),
                            "precision_at_20": round(precision_at_k(y_true, vals, 20), 5),
                            "precision_at_50": round(precision_at_k(y_true, vals, 50), 5),
                            "positive_edges": pos_count,
                            "negative_pairs": neg_count,
                            "cutoff_year": int(cutoff_year),
                        })

    eval_df = pd.DataFrame(eval_rows)
    if not eval_df.empty:
        eval_df = eval_df.sort_values(["roc_auc", "precision_at_50"], ascending=[False, False]).reset_index(drop=True)
        best_method = str(eval_df.iloc[0]["method"])
    else:
        best_method = "adamic_adar"

    # Predict top future links on the full current topic graph.
    full_nodes = sorted(G_full.nodes())
    full_non_edges = [(u, v) for u, v in combinations(full_nodes, 2) if not G_full.has_edge(u, v)]
    top_df = score_non_edges(G_full, full_non_edges)
    if not top_df.empty:
        top_df = top_df.sort_values(
            [best_method, "common_neighbors", "topic_a", "topic_b"],
            ascending=[False, False, True, True],
        ).head(top_k).reset_index(drop=True)
        top_df.insert(0, "rank", np.arange(1, len(top_df) + 1))
        membership = membership or {}
        top_df["community_a"] = top_df["topic_a"].map(membership).fillna(0).astype(int)
        top_df["community_b"] = top_df["topic_b"].map(membership).fillna(0).astype(int)
        top_df["cross_community"] = top_df["community_a"] != top_df["community_b"]
        for col in ("adamic_adar", "resource_allocation", "jaccard"):
            top_df[col] = top_df[col].round(5)

    summary = {
        "cutoff_year": int(cutoff_year) if cutoff_year is not None else None,
        "train_nodes": int(train_nodes),
        "train_edges": int(train_edges),
        "common_nodes": int(common_count),
        "positive_new_edges": int(pos_count),
        "negative_pairs": int(neg_count),
        "best_method": best_method,
        "best_roc_auc": float(eval_df.iloc[0]["roc_auc"]) if not eval_df.empty else None,
        "best_precision_at_20": float(eval_df.iloc[0]["precision_at_20"]) if not eval_df.empty else None,
        "best_precision_at_50": float(eval_df.iloc[0]["precision_at_50"]) if not eval_df.empty else None,
        "predicted_pairs_saved": int(len(top_df)),
    }
    return eval_df, top_df, summary


def _resolve_periods(year_series, periods=None):
    valid = year_series.dropna()
    if valid.empty:
        return []
    if periods is not None:
        return list(periods)
    min_y, max_y = int(valid.min()), int(valid.max())
    if min_y <= 2018 and max_y >= 2025:
        return list(DEFAULT_PERIODS)
    years = sorted(int(y) for y in valid.unique())
    if len(years) <= 4:
        return [(str(y), y, y) for y in years]
    chunks = np.array_split(years, 4)
    out = []
    for chunk in chunks:
        a, b = int(chunk[0]), int(chunk[-1])
        out.append((f"{a}-{b}" if a != b else str(a), a, b))
    return out


def run_temporal_evolution(
    edges,
    repos,
    topic_graph_fn,
    periods=None,
    min_frequency=8,
    max_topics=250,
    min_shared=2,
    min_jaccard=0.015,
):
    """Build chronological Topic-Topic snapshots and track global & topic metrics."""
    repo_years = _extract_repo_years(repos)
    resolved = _resolve_periods(repo_years, periods)
    if not resolved:
        return pd.DataFrame(), pd.DataFrame(), None

    summary_rows = []
    topic_rows = []
    for label, y_start, y_end in resolved:
        ids = set(repo_years[(repo_years >= y_start) & (repo_years <= y_end)].index)
        sub_edges = edges[edges["question_id"].isin(ids)]
        if sub_edges.empty:
            continue
        Gp = topic_graph_fn(sub_edges, min_frequency, max_topics, min_shared, min_jaccard)
        n_nodes = Gp.number_of_nodes()
        n_edges = Gp.number_of_edges()
        if n_nodes == 0:
            continue
        if n_edges > 0:
            groups = nx.community.louvain_communities(Gp, weight="weight", seed=42, resolution=1)
            mod = float(nx.community.modularity(Gp, groups, weight="weight", resolution=1))
        else:
            groups = [{node} for node in Gp]
            mod = 0.0
        ordered = sorted(groups, key=lambda g: (-len(g), min(map(str, g))))
        comm_map = {node: idx + 1 for idx, grp in enumerate(ordered) for node in grp}
        deg_c = nx.degree_centrality(Gp)
        k_sample = min(80, n_nodes)
        btw = nx.betweenness_centrality(
            Gp, k=k_sample if k_sample < n_nodes else None, normalized=True, seed=42, weight=None,
        )
        summary_rows.append({
            "period": label,
            "year_start": int(y_start),
            "year_end": int(y_end),
            "question_count": int(len(ids)),
            "nodes": int(n_nodes),
            "edges": int(n_edges),
            "density": round(float(nx.density(Gp)), 5),
            "average_clustering": round(float(nx.average_clustering(Gp)), 5),
            "communities": int(len(ordered)),
            "modularity": round(mod, 5),
        })
        for node in sorted(Gp.nodes()):
            topic_rows.append({
                "period": label,
                "topic": node,
                "question_count": int(Gp.nodes[node].get("question_count", 0)),
                "degree": int(Gp.degree(node)),
                "degree_centrality": round(float(deg_c[node]), 5),
                "betweenness": round(float(btw[node]), 5),
                "community": int(comm_map[node]),
            })

    summary_df = pd.DataFrame(summary_rows)
    topics_df = pd.DataFrame(topic_rows)
    temporal_summary = {
        "periods": [row["period"] for row in summary_rows],
        "min_frequency": int(min_frequency),
        "min_shared": int(min_shared),
        "min_jaccard": float(min_jaccard),
        "snapshots": len(summary_rows),
    } if summary_rows else None
    return summary_df, topics_df, temporal_summary
