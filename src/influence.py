"""Influence Maximization (IC/LT + CELF) on Topic Network and Repo Maximum Coverage."""
from collections import deque
import heapq
import time

import networkx as nx
import numpy as np
import pandas as pd

MODELS = ("ic", "lt")
PROB_MODES = ("weighted_cascade", "conditional")


def build_diffusion_graph(G, prob_mode="weighted_cascade", scale=0.25):
    """Convert undirected topic graph to directed diffusion graph.

    - weighted_cascade: p(u -> v) = w(u, v) / sum_{x in N(v)} w(x, v) (in-weights sum to 1).
    - conditional: p(u -> v) = min(1, scale * shared_repos(u, v) / repo_count(u)).
    """
    if prob_mode not in PROB_MODES:
        raise ValueError(f"Unknown prob_mode {prob_mode!r}; expected one of {PROB_MODES}")
    DG = nx.DiGraph()
    for node, attrs in G.nodes(data=True):
        DG.add_node(node, **attrs)
    if prob_mode == "conditional":
        scale = max(0.0, float(scale))
        for u, v, data in G.edges(data=True):
            shared = float(data.get("shared_questions", data.get("shared_repos", data.get("weight", 0.0))))
            for src, dst in ((u, v), (v, u)):
                freq = float(G.nodes[src].get("question_count", G.nodes[src].get("repo_count", 0)))
                if freq > 0 and shared > 0:
                    prob = min(1.0, scale * (shared / freq))
                    if prob > 0:
                        DG.add_edge(src, dst, prob=prob)
        return DG

    for node in G:
        neighbors = list(G.neighbors(node))
        if not neighbors:
            continue
        weights = [max(0.0, float(G[nbr][node].get("weight", 1.0))) for nbr in neighbors]
        total = sum(weights)
        if total <= 0:
            prob = 1.0 / len(neighbors)
            for nbr in neighbors:
                DG.add_edge(nbr, node, prob=prob)
        else:
            for nbr, weight in zip(neighbors, weights):
                if weight > 0:
                    DG.add_edge(nbr, node, prob=weight / total)
    return DG


def _sample_realizations(DG, model, mc, seed):
    """Pre-sample live-edge realizations (exact for IC and for LT via KKT 2003 Thm 2.5).

    Using a fixed bank of live-edge realizations guarantees strict monotone submodularity
    for every evaluation, making CELF exact relative to Greedy.
    """
    nodes = sorted(DG.nodes())
    idx = {node: i for i, node in enumerate(nodes)}
    n = len(nodes)
    rng = np.random.default_rng(seed)

    if model == "ic":
        edge_u, edge_v, edge_p = [], [], []
        for u, v, data in DG.edges(data=True):
            edge_u.append(idx[u])
            edge_v.append(idx[v])
            edge_p.append(float(data.get("prob", 0.0)))
        edge_u = np.asarray(edge_u, dtype=np.int32)
        edge_v = np.asarray(edge_v, dtype=np.int32)
        edge_p = np.asarray(edge_p, dtype=np.float64)
        realizations = []
        for _ in range(mc):
            adj = [[] for _ in range(n)]
            if len(edge_p):
                active = rng.random(len(edge_p)) < edge_p
                for u, v in zip(edge_u[active], edge_v[active]):
                    adj[u].append(int(v))
            realizations.append(adj)
        return nodes, idx, realizations

    if model == "lt":
        incoming = [[] for _ in range(n)]
        for u, v, data in DG.edges(data=True):
            p = float(data.get("prob", 0.0))
            if p > 0:
                incoming[idx[v]].append((idx[u], p))
        in_sources = []
        in_cumprobs = []
        for v in range(n):
            if incoming[v]:
                srcs = [u for u, _ in incoming[v]]
                raw = np.asarray([p for _, p in incoming[v]], dtype=np.float64)
                total_in = float(raw.sum())
                if total_in > 1.0:
                    raw = raw / total_in
                in_sources.append(srcs)
                in_cumprobs.append(np.cumsum(raw))
            else:
                in_sources.append([])
                in_cumprobs.append(None)
        realizations = []
        for _ in range(mc):
            adj = [[] for _ in range(n)]
            draws = rng.random(n)
            for v in range(n):
                cum = in_cumprobs[v]
                if cum is None:
                    continue
                pos = int(np.searchsorted(cum, draws[v], side="right"))
                if pos < len(in_sources[v]):
                    adj[in_sources[v][pos]].append(v)
            realizations.append(adj)
        return nodes, idx, realizations

    raise ValueError(f"Unknown diffusion model {model!r}; expected one of {MODELS}")


def _spread_from_realizations(seed_indices, realizations):
    if not seed_indices or not realizations:
        return 0.0
    total = 0
    for adj in realizations:
        visited = set(seed_indices)
        queue = deque(seed_indices)
        while queue:
            u = queue.popleft()
            for v in adj[u]:
                if v not in visited:
                    visited.add(v)
                    queue.append(v)
        total += len(visited)
    return total / len(realizations)


def simulate_ic(DG, seeds, mc=100, seed=42):
    """Estimate expected spread under Independent Cascade."""
    _, idx, realizations = _sample_realizations(DG, "ic", mc, seed)
    seed_indices = [idx[s] for s in seeds if s in idx]
    return _spread_from_realizations(seed_indices, realizations)


def simulate_lt(DG, seeds, mc=100, seed=42):
    """Estimate expected spread under Linear Threshold."""
    _, idx, realizations = _sample_realizations(DG, "lt", mc, seed)
    seed_indices = [idx[s] for s in seeds if s in idx]
    return _spread_from_realizations(seed_indices, realizations)


def celf(DG, k, model="ic", mc=100, seed=42, _bank=None):
    """Cost-Effective Lazy Forward (CELF) seed selection."""
    nodes, idx, realizations = _bank if _bank is not None else _sample_realizations(DG, model, mc, seed)
    k = min(k, len(nodes))
    if k <= 0:
        return [], 0

    evals = 0
    # Heap entries: (-marginal_gain, node_idx, last_updated_iteration)
    heap = []
    for u in range(len(nodes)):
        gain = _spread_from_realizations([u], realizations)
        evals += 1
        heap.append((-gain, u, 0))
    heapq.heapify(heap)

    selected = []
    current_spread = 0.0
    steps = []

    for step in range(1, k + 1):
        while heap:
            neg_gain, u, updated = heapq.heappop(heap)
            if updated == step - 1:
                gain = -neg_gain
                selected.append(u)
                current_spread += gain
                steps.append({
                    "k": step,
                    "seed": nodes[u],
                    "marginal_gain": round(float(gain), 4),
                    "expected_spread": round(float(current_spread), 4),
                })
                break
            new_spread = _spread_from_realizations(selected + [u], realizations)
            evals += 1
            heapq.heappush(heap, (-(new_spread - current_spread), u, step - 1))

    return steps, evals


def _baseline_orders(DG, metrics_df, k):
    """Return top-k node lists for centrality/frequency baselines."""
    pr = nx.pagerank(DG, weight="prob") if DG.number_of_nodes() else {}
    df = metrics_df.copy()
    df["pagerank"] = df["topic"].map(pr).fillna(0.0)
    orders = {}
    freq_col = "question_count" if "question_count" in df.columns else "repo_count"
    for name, col in (
        ("degree", "degree"),
        ("pagerank", "pagerank"),
        ("betweenness", "betweenness"),
        ("frequency", freq_col),
    ):
        ranked = df.sort_values([col, "topic"], ascending=[False, True]).head(k)
        orders[name] = ranked["topic"].tolist()
    return orders


def run_topic_influence(G, metrics_df, k=10, mc=100, seed=42, prob_mode="weighted_cascade", scale=0.25):
    """Run IC and LT Influence Maximization (CELF vs 4 baselines) on the topic graph."""
    if G.number_of_nodes() == 0:
        empty_curves = pd.DataFrame(columns=[
            "model", "method", "k", "expected_spread", "spread_pct",
            "communities_covered", "seed_added", "marginal_gain",
        ])
        empty_seeds = pd.DataFrame(columns=[
            "model", "method", "rank", "topic", "question_count",
            "community", "marginal_gain", "expected_spread",
        ])
        return empty_curves, empty_seeds, {"k": 0, "mc": mc, "models": {}}

    t0 = time.perf_counter()
    DG = build_diffusion_graph(G, prob_mode=prob_mode, scale=scale)
    n_nodes = DG.number_of_nodes()
    k_eff = min(int(k), n_nodes)
    attrs = metrics_df.set_index("topic")
    baselines = _baseline_orders(DG, metrics_df, k_eff)

    curve_rows = []
    seed_rows = []
    model_summary = {}

    for model in MODELS:
        m_start = time.perf_counter()
        bank = _sample_realizations(DG, model, mc, seed)
        _, idx, realizations = bank

        celf_steps, celf_evals = celf(DG, k_eff, model=model, mc=mc, seed=seed, _bank=bank)
        seen_comms = set()
        for step in celf_steps:
            topic = step["seed"]
            comm = int(attrs.loc[topic, "community"]) if topic in attrs.index else 0
            q_count = int(attrs.loc[topic, "question_count"]) if (topic in attrs.index and "question_count" in attrs.columns) else 0
            seen_comms.add(comm)
            spread = step["expected_spread"]
            curve_rows.append({
                "model": model, "method": "celf", "k": step["k"],
                "expected_spread": spread,
                "spread_pct": round(100.0 * spread / n_nodes, 2),
                "communities_covered": len(seen_comms),
                "seed_added": topic,
                "marginal_gain": step["marginal_gain"],
            })
            seed_rows.append({
                "model": model, "method": "celf", "rank": step["k"],
                "topic": topic, "question_count": q_count, "community": comm,
                "marginal_gain": step["marginal_gain"], "expected_spread": spread,
            })

        baseline_final = {}
        for method, ordered_topics in baselines.items():
            prev_spread = 0.0
            seen_comms = set()
            chosen_indices = []
            for rank, topic in enumerate(ordered_topics, start=1):
                if topic not in idx:
                    continue
                chosen_indices.append(idx[topic])
                spread = _spread_from_realizations(chosen_indices, realizations)
                gain = spread - prev_spread
                prev_spread = spread
                comm = int(attrs.loc[topic, "community"]) if topic in attrs.index else 0
                q_count = int(attrs.loc[topic, "question_count"]) if (topic in attrs.index and "question_count" in attrs.columns) else 0
                seen_comms.add(comm)
                curve_rows.append({
                    "model": model, "method": method, "k": rank,
                    "expected_spread": round(float(spread), 4),
                    "spread_pct": round(100.0 * spread / n_nodes, 2),
                    "communities_covered": len(seen_comms),
                    "seed_added": topic,
                    "marginal_gain": round(float(gain), 4),
                })
                seed_rows.append({
                    "model": model, "method": method, "rank": rank,
                    "topic": topic, "question_count": q_count, "community": comm,
                    "marginal_gain": round(float(gain), 4),
                    "expected_spread": round(float(spread), 4),
                })
            baseline_final[method] = {
                "expected_spread": round(float(prev_spread), 4),
                "communities_covered": len(seen_comms),
            }

        celf_final = celf_steps[-1]["expected_spread"] if celf_steps else 0.0
        celf_comms = len({
            int(attrs.loc[s["seed"], "community"])
            for s in celf_steps if s["seed"] in attrs.index
        })
        naive_evals = sum(n_nodes - i for i in range(k_eff))
        model_summary[model] = {
            "celf_spread": celf_final,
            "celf_spread_pct": round(100.0 * celf_final / n_nodes, 2),
            "celf_communities_covered": celf_comms,
            "celf_evals": celf_evals,
            "naive_greedy_evals": naive_evals,
            "baselines": baseline_final,
            "seconds": round(time.perf_counter() - m_start, 3),
        }

    summary = {
        "edge_probability": prob_mode,
        "scale": float(scale) if prob_mode == "conditional" else None,
        "k": k_eff,
        "mc": int(mc),
        "seed": int(seed),
        "nodes": n_nodes,
        "total_seconds": round(time.perf_counter() - t0, 3),
        "models": model_summary,
    }
    return pd.DataFrame(curve_rows), pd.DataFrame(seed_rows), summary


def run_repo_coverage(edges, questions, hubs, k=10):
    """Maximum Coverage on bipartite Question-Tag graph: Greedy vs Top Score vs Top HITS Hub."""
    cols = ["method", "k", "question_id", "title", "score", "tags_covered", "coverage_pct", "new_tags"]
    if edges.empty or questions.empty or k <= 0:
        return pd.DataFrame(columns=cols)

    q_tags = edges.groupby("question_id")["tag"].agg(set).to_dict()
    total_tags = int(edges["tag"].nunique())
    if not q_tags or total_tags == 0:
        return pd.DataFrame(columns=cols)

    k_eff = min(int(k), len(q_tags))
    q_meta = questions.set_index("question_id")[["title", "score"]].to_dict("index")

    heap = [(-len(tags), qid, 0) for qid, tags in q_tags.items() if qid in q_meta]
    heapq.heapify(heap)
    covered = set()
    rows = []

    for step in range(1, k_eff + 1):
        while heap:
            neg_gain, qid, updated = heapq.heappop(heap)
            if updated == step - 1:
                new_count = -neg_gain
                covered |= q_tags[qid]
                meta = q_meta[qid]
                rows.append({
                    "method": "greedy_coverage", "k": step,
                    "question_id": int(qid), "title": meta["title"],
                    "score": int(meta["score"]),
                    "tags_covered": len(covered),
                    "coverage_pct": round(100.0 * len(covered) / total_tags, 2),
                    "new_tags": int(new_count),
                })
                break
            gain = len(q_tags[qid] - covered)
            heapq.heappush(heap, (-gain, qid, step - 1))

    valid_q = questions[questions["question_id"].isin(q_tags)]
    score_ids = valid_q.sort_values(["score", "question_id"], ascending=[False, True]).head(k_eff)["question_id"].tolist()
    hub_ids = (hubs[hubs["question_id"].isin(q_tags)]
               .sort_values(["hub_score", "question_id"], ascending=[False, True])
               .head(k_eff)["question_id"].tolist())

    for method, ordered_ids in (("top_score", score_ids), ("top_hits_hub", hub_ids)):
        covered = set()
        for step, qid in enumerate(ordered_ids, start=1):
            tags = q_tags[qid]
            new_count = len(tags - covered)
            covered |= tags
            meta = q_meta[qid]
            rows.append({
                "method": method, "k": step,
                "question_id": int(qid), "title": meta["title"],
                "score": int(meta["score"]),
                "tags_covered": len(covered),
                "coverage_pct": round(100.0 * len(covered) / total_tags, 2),
                "new_tags": int(new_count),
            })

    return pd.DataFrame(rows, columns=cols)
