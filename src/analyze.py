
"""Repo-Topic bipartite network, Topic co-occurrence network and SNA outputs."""
import argparse
import json
import time
from collections import Counter
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from .influence import run_repo_coverage, run_topic_influence
from .temporal_link import run_link_prediction, run_temporal_evolution


def topic_graph(edges, min_frequency=12, max_topics=250, min_shared=3, min_jaccard=.015):
    """Tag-tag weighted network; Jaccard of question occurrence sets."""
    # Break frequency ties by tag name so the cutoff is stable across platforms.
    frequency = edges.groupby("tag").question_id.nunique().sort_index().sort_values(ascending=False, kind="stable")
    eligible = frequency[frequency >= min_frequency].head(max_topics)
    selected = set(eligible.index)
    G = nx.Graph()
    for tag, count in eligible.items():
        G.add_node(tag, question_count=int(count), kind="tag")
    filtered = edges[edges.tag.isin(selected)]
    cooccurrences = Counter()
    for _, group in filtered.groupby("question_id", sort=False):
        tags = sorted(set(group.tag))
        cooccurrences.update(combinations(tags, 2))
    for (a, b), shared in cooccurrences.items():
        denom = int(eligible[a] + eligible[b] - shared)
        score = shared / denom if denom else 0
        if shared >= min_shared and score >= min_jaccard:
            G.add_edge(a, b, weight=round(score, 8), shared_questions=int(shared))
    return G


def bipartite_hits(edges, iterations=100, tolerance=1e-10):
    """HITS on directed Question -> Tag two-mode network via sparse linear algebra."""
    questions = sorted(set(edges.question_id))
    tags = sorted(set(edges.tag))
    if not questions or not tags:
        return pd.DataFrame(columns=["question_id", "hub_score"]), pd.DataFrame(columns=["topic", "authority_score"])
    q_idx = {value: index for index, value in enumerate(questions)}
    t_idx = {value: index for index, value in enumerate(tags)}
    row = edges.question_id.map(q_idx).to_numpy()
    col = edges.tag.map(t_idx).to_numpy()
    M = csr_matrix((np.ones(len(edges)), (row, col)), shape=(len(questions), len(tags)))
    authority = np.ones(len(tags)) / np.sqrt(len(tags))
    for _ in range(iterations):
        hubs = M @ authority
        hubs = hubs / (np.linalg.norm(hubs) or 1)
        updated = M.T @ hubs
        updated = updated / (np.linalg.norm(updated) or 1)
        if np.linalg.norm(updated - authority) < tolerance:
            authority = updated
            break
        authority = updated
    hubs = M @ authority
    hubs = hubs / (np.linalg.norm(hubs, 1) or 1)
    authority = authority / (np.linalg.norm(authority, 1) or 1)
    return (pd.DataFrame({"question_id": questions, "hub_score": hubs}),
            pd.DataFrame({"topic": tags, "authority_score": authority}))


def network_metrics(G, approx_betweenness_k=80):
    if G.number_of_nodes() == 0:
        raise ValueError("Topic graph has no nodes: decrease --min-frequency")
    degree = nx.degree_centrality(G)
    betweenness_k = min(approx_betweenness_k, len(G))
    between = nx.betweenness_centrality(G, k=betweenness_k if betweenness_k < len(G) else None,
                                        normalized=True, seed=42, weight=None)
    closeness = nx.closeness_centrality(G)
    try:
        eigenvector = nx.eigenvector_centrality(G, max_iter=2000, tol=1e-7, weight="weight")
    except nx.PowerIterationFailedConvergence:
        eigenvector = {node: 0 for node in G}
    clustering = nx.clustering(G, weight=None)
    weighted_degree = dict(G.degree(weight="weight"))
    rows = [{
        "topic": node, "question_count": G.nodes[node].get("question_count", 0),
        "degree": G.degree(node), "degree_centrality": degree[node],
        "weighted_degree": weighted_degree[node], "betweenness": between[node],
        "closeness": closeness[node], "eigenvector": eigenvector[node],
        "clustering_coefficient": clustering[node]
    } for node in G]
    largest = max(nx.connected_components(G), key=len)
    giant = G.subgraph(largest).copy()
    summary = {
        "nodes": G.number_of_nodes(), "edges": G.number_of_edges(),
        "density": nx.density(G),
        "connected_components": nx.number_connected_components(G),
        "giant_component_nodes": giant.number_of_nodes(),
        "average_clustering": nx.average_clustering(G),
        "average_path_length_giant": nx.average_shortest_path_length(giant),
        "diameter_giant": nx.diameter(giant),
        "betweenness_approx_sample_size": betweenness_k if betweenness_k < len(G) else None,
        "path_definition": "unweighted edges; largest connected component only",
    }
    return pd.DataFrame(rows), summary


ALGORITHMS = ("louvain", "leiden", "girvan_newman", "label_propagation")


def canonical_groups(groups):
    """Return stable community ordering for reproducible CSV/GEXF labels."""
    return [set(group) for group in sorted((set(group) for group in groups),
                                           key=lambda group: min(map(str, group)))]


def weighted_modularity(G, groups):
    if G.number_of_edges() == 0:
        return 0.0
    return float(nx.community.modularity(G, groups, weight="weight", resolution=1))


def girvan_newman_communities(G, max_removals=None, seconds=30.0):
    """Divisive GN with unweighted betweenness and weighted original-graph Q.

    Uses igraph's C edge-betweenness implementation for exhaustive dendrograms
    when max_removals is None or >= edge count; falls back to bounded removal
    (reporting TRUNCATED if the budget is reached before exhausting edges).
    """
    original = nx.Graph(G)
    m = original.number_of_edges()
    if m == 0:
        groups = canonical_groups([{node} for node in original])
        return groups, 0.0, "COMPLETED", {"removals": 0, "max_removals": max_removals, "time_limit_seconds": seconds}

    if max_removals is None or max_removals >= m:
        try:
            import igraph as ig
            nodes = sorted(map(str, original.nodes()))
            index = {node: i for i, node in enumerate(nodes)}
            pairs = [(index[str(a)], index[str(b)]) for a, b in original.edges()]
            weights = [float(original[str(a)][str(b)].get("weight", 1.0)) for a, b in original.edges()]
            ig_graph = ig.Graph(n=len(nodes), edges=pairs, directed=False)
            ig_graph.es["weight"] = weights
            dendrogram = ig_graph.community_edge_betweenness(directed=False)
            # Search all merge levels for maximum weighted modularity on the original graph.
            min_k = len(ig_graph.connected_components())
            best_k, best_q = min_k, -float("inf")
            for k in range(min_k, len(nodes) + 1):
                q = ig_graph.modularity(dendrogram.as_clustering(n=k), weights="weight")
                if q > best_q:
                    best_q, best_k = q, k
            clustering = dendrogram.as_clustering(n=best_k)
            best = canonical_groups([{nodes[pos] for pos in group} for group in clustering])
            score = weighted_modularity(original, best)
            return best, score, "COMPLETED", {
                "backend": "igraph.community_edge_betweenness",
                "removals": m,
                "merges": len(dendrogram.merges),
                "max_removals": max_removals,
                "time_limit_seconds": seconds,
            }
        except ImportError:
            pass

    work = nx.Graph(G)
    best = canonical_groups(nx.connected_components(work))
    best_q = weighted_modularity(original, best)
    prev_components = len(best)
    trace = [{"step": 0, "communities": prev_components, "modularity": best_q}]
    start = time.perf_counter()
    status = "COMPLETED"
    removals = 0
    limit = m if max_removals is None else max_removals
    while work.number_of_edges():
        if removals >= limit or time.perf_counter() - start >= seconds:
            status = "TRUNCATED"
            break
        centrality = nx.edge_betweenness_centrality(work, weight=None)
        highest = max(centrality.values())
        edge = min(tuple(sorted(map(str, candidate))) for candidate, value in centrality.items()
                   if value == highest)
        work.remove_edge(*edge)
        removals += 1
        groups = canonical_groups(nx.connected_components(work))
        # Only recompute modularity when removing an edge splits a component.
        if len(groups) != prev_components:
            score = weighted_modularity(original, groups)
            prev_components = len(groups)
        else:
            score = trace[-1]["modularity"]
        trace.append({"step": removals, "removed_edge": list(edge),
                      "edge_betweenness": float(highest), "communities": len(groups),
                      "modularity": score})
        if score > best_q:
            best, best_q = groups, score
    return best, best_q, status, {"removals": removals, "max_removals": max_removals,
                                  "time_limit_seconds": seconds, "trace": trace}


def leiden_communities(G, seed=42):
    """Run genuine Leiden modularity optimization; never substitute another method."""
    try:
        import igraph as ig
        import leidenalg as la
    except ImportError as error:
        return None, None, "UNAVAILABLE", {"reason": "igraph and leidenalg are required", "error": repr(error)}
    nodes = sorted(map(str, G.nodes()))
    index = {node: i for i, node in enumerate(nodes)}
    pairs = [(index[str(a)], index[str(b)]) for a, b in G.edges()]
    weights = [float(G[str(a)][str(b)].get("weight", 1.0)) for a, b in G.edges()]
    graph = ig.Graph(n=len(nodes), edges=pairs, directed=False)
    partition = la.ModularityVertexPartition(graph, weights=weights)
    optimiser = la.Optimiser()
    optimiser.set_rng_seed(seed)
    optimiser.optimise_partition(partition, n_iterations=-1)
    groups = canonical_groups([{nodes[position] for position in group} for group in partition])
    return groups, weighted_modularity(G, groups), "COMPLETED", {
        "seed": seed, "backend": "leidenalg.ModularityVertexPartition",
        "backend_quality": float(partition.quality()),
    }


def run_community_algorithms(G, gn_max_removals=None, gn_seconds=30.0):
    """Execute comparable partitions on one original weighted topic graph."""
    runs = []
    for algorithm in ALGORITHMS:
        started = time.perf_counter()
        try:
            if G.number_of_edges() == 0:
                groups, score, status, details = canonical_groups([{node} for node in G]), 0.0, "COMPLETED", {"reason": "no_edges"}
            elif algorithm == "louvain":
                groups = canonical_groups(nx.community.louvain_communities(G, weight="weight", seed=42, resolution=1))
                score, status, details = weighted_modularity(G, groups), "COMPLETED", {"seed": 42}
            elif algorithm == "label_propagation":
                groups = canonical_groups(nx.community.asyn_lpa_communities(G, weight="weight", seed=42))
                score, status, details = weighted_modularity(G, groups), "COMPLETED", {"seed": 42}
            elif algorithm == "leiden":
                groups, score, status, details = leiden_communities(G, seed=42)
            else:
                groups, score, status, details = girvan_newman_communities(G, gn_max_removals, gn_seconds)
            runs.append({"algorithm": algorithm, "status": status, "groups": groups,
                         "modularity": score, "seconds": time.perf_counter() - started,
                         "details": details})
        except Exception as error:
            runs.append({"algorithm": algorithm, "status": "FAILED", "groups": None,
                         "modularity": None, "seconds": time.perf_counter() - started,
                         "details": {"error": repr(error)}})
    return runs


def detect_communities(G):
    """Backward-compatible default: return Louvain groups and comparisons."""
    runs = run_community_algorithms(G)
    louvain = next(run for run in runs if run["algorithm"] == "louvain")
    scores = [{"algorithm": run["algorithm"].replace("_", " ").title(),
               "status": run["status"], "communities": len(run["groups"]) if run["groups"] is not None else None,
               "modularity": run["modularity"], "seconds": run["seconds"], "details": run["details"]}
              for run in runs]
    return louvain["groups"], "Louvain", louvain["modularity"], scores


def assign_repository_communities(edges, questions, membership):
    """Assign questions to the dominant community of their observed tags."""
    rows = []
    for question_id, group in edges.groupby("question_id", sort=False):
        labels = [membership[t] for t in group.tag if t in membership]
        counts = Counter(labels)
        if counts:
            community, votes = sorted(counts.items(), key=lambda x: (-x[1], x[0]))[0]
            confidence = votes / len(labels)
        else:
            community, votes, confidence = 0, 0, 0.0
        rows.append({
            "question_id": question_id,
            "community": int(community),  # zero means unclassified
            "matching_tags": int(len(labels)),
            "total_tags": int(group.tag.nunique()),
            "community_votes": int(votes),
            "community_confidence": round(confidence, 5),
            "tag_coverage": round(len(labels) / len(group), 5),
        })
    result = pd.DataFrame(rows)
    merge_cols = [c for c in ("question_id", "title", "url", "primary_tag", "score", "view_count") if c in questions.columns]
    return result.merge(
        questions[merge_cols],
        on="question_id", how="left", validate="one_to_one"
    )


def memberships(groups):
    return {node: index + 1 for index, nodes in enumerate(sorted(groups, key=lambda nodes: (-len(nodes), min(map(str, nodes)))))
            for node in nodes}


def write_partition_graph(G, membership, destination):
    graph = nx.Graph(G)
    degree = nx.degree_centrality(graph)
    for node in graph:
        graph.nodes[node]["community"] = int(membership[node])
        graph.nodes[node]["degree_centrality"] = float(degree[node])
    nx.write_gexf(graph, destination)


def load_and_clean_inputs(processed):
    """Read Question-Tag inputs and normalize identifiers before constructing graphs."""
    edges_path = processed / "question_tags.csv"
    questions_path = processed / "questions.csv"

    edges = pd.read_csv(edges_path, dtype={"question_id": "string", "tag": "string"}, keep_default_na=False)
    questions = pd.read_csv(questions_path, dtype={"question_id": "string"})

    required_edges = {"question_id", "tag"}
    required_questions = {"question_id", "title", "url", "primary_tag", "score"}
    for label, df, required in (
        (str(edges_path), edges, required_edges),
        (str(questions_path), questions, required_questions),
    ):
        missing_columns = required.difference(df.columns)
        if missing_columns:
            raise ValueError(f"{label}: missing required columns: {sorted(missing_columns)}")

    edges_before = len(edges)
    questions_before = len(questions)
    for column in ("question_id", "tag"):
        edges[column] = edges[column].astype("string").str.strip()
        edges[column] = edges[column].mask(edges[column].eq(""), pd.NA)
    questions["question_id"] = questions["question_id"].astype("string").str.strip()
    questions["question_id"] = questions["question_id"].mask(questions["question_id"].eq(""), pd.NA)

    edges = edges.dropna(subset=["question_id", "tag"])
    edges = edges.drop_duplicates(subset=["question_id", "tag"]).copy()
    questions = questions.dropna(subset=["question_id"]).copy()

    duplicated_ids = questions["question_id"].duplicated(keep=False)
    if duplicated_ids.any():
        examples = questions.loc[duplicated_ids, "question_id"].head(5).tolist()
        raise ValueError(f"{questions_path}: duplicate question_id values, examples: {examples}")

    if edges.empty:
        raise ValueError(
            f"{edges_path}: no valid Question-Tag links remain after cleaning. "
            "Check that question_id and tag contain non-empty values."
        )

    print(
        "[INFO] Cleaned Question-Tag edges: "
        f"{edges_before} -> {len(edges)} "
        f"(removed {edges_before - len(edges)} invalid or duplicate rows)"
    )
    if questions_before != len(questions):
        print(f"[INFO] Questions with valid IDs: {questions_before} -> {len(questions)}")
    print(f"[INFO] Unique tags: {edges['tag'].nunique()}; "
          f"unique questions in edges: {edges['question_id'].nunique()}")

    return edges, questions


def analyze(processed, out, min_frequency=12, max_topics=250, min_shared=3, min_jaccard=.015,
            algorithm="louvain", gn_max_removals=None, gn_seconds=30.0,
            im_k=10, im_mc=100, skip_influence=False, skip_temporal=False):
    processed, out = Path(processed), Path(out)
    out.mkdir(parents=True, exist_ok=True)

    edges, repos = load_and_clean_inputs(processed)
    manifest = json.loads((processed / "manifest.json").read_text(encoding="utf-8"))

    G = topic_graph(edges, min_frequency, max_topics, min_shared, min_jaccard)
    metrics, summary = network_metrics(G)
    if algorithm not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm {algorithm!r}; choose one of: {', '.join(ALGORITHMS)}")
    runs = run_community_algorithms(G, gn_max_removals=gn_max_removals, gn_seconds=gn_seconds)
    selected = next(run for run in runs if run["algorithm"] == algorithm)

    if selected["status"] not in ("COMPLETED", "TRUNCATED") or selected["groups"] is None:
        raise RuntimeError(f"Selected algorithm {algorithm} is {selected['status']}: {selected['details']}")

    communities = selected["groups"]
    method = algorithm.replace("_", " ").title()
    quality = selected["modularity"]
    membership = memberships(communities)
    comparison_rows = []

    for run in runs:
        comparison_rows.append({
            "algorithm_key": run["algorithm"],
            "algorithm": run["algorithm"].replace("_", " ").title(),
            "status": run["status"],
            "communities": len(run["groups"]) if run["groups"] is not None else None,
            "modularity": run["modularity"], "seconds": run["seconds"],
            "details_json": json.dumps(run["details"], ensure_ascii=False, sort_keys=True),
        })

        if run["groups"] is None:
            continue

        algorithm_membership = memberships(run["groups"])
        pd.DataFrame(sorted(algorithm_membership.items()), columns=["topic", "community"]).to_csv(
            out / f"topic_communities_{run['algorithm']}.csv", index=False)

        algorithm_questions = assign_repository_communities(edges, repos, algorithm_membership)
        algorithm_questions.sort_values(
            ["community", "community_confidence", "score"],
            ascending=[True, False, False]
        ).to_csv(
            out / f"question_communities_{run['algorithm']}.csv", index=False
        )
        write_partition_graph(
            G, algorithm_membership,
            out / f"topic_network_{run['algorithm']}.gexf"
        )

    pd.DataFrame(comparison_rows).to_csv(out / "community_comparisons.csv", index=False)
    metrics["community"] = metrics.topic.map(membership)
    repo_communities = assign_repository_communities(edges, repos, membership)

    repo_communities.sort_values(
        ["community", "community_confidence", "score"],
        ascending=[True, False, False],
    ).to_csv(out / "question_communities.csv", index=False)

    hubs, authorities = bipartite_hits(edges)
    metrics = metrics.merge(authorities, on="topic", how="left")
    metrics = metrics.sort_values("degree_centrality", ascending=False)
    metrics.to_csv(out / "topic_centrality.csv", index=False)

    hubs = hubs.merge(repos[["question_id", "title"]], on="question_id", how="left")
    hubs.sort_values("hub_score", ascending=False).to_csv(out / "question_hubs.csv", index=False)

    member_counts = metrics.groupby("community").agg(
        tags=("topic", "count"),
        question_occurrences=("question_count", "sum")
    ).reset_index()
    member_counts.to_csv(out / "communities.csv", index=False)

    for node in G:
        G.nodes[node]["community"] = int(membership[node])
        G.nodes[node]["degree_centrality"] = float(nx.degree_centrality(G)[node])

    write_partition_graph(G, membership, out / "topic_network.gexf")
    louvain = next(run for run in runs if run["algorithm"] == "louvain")

    im_summary = None
    if not skip_influence:
        im_curves, im_seeds, im_summary = run_topic_influence(G, metrics, k=im_k, mc=im_mc, seed=42)
        im_curves.to_csv(out / "influence_curves.csv", index=False)
        im_seeds.to_csv(out / "influence_seeds.csv", index=False)
        repo_cov = run_repo_coverage(edges, repos, hubs, k=im_k)
        repo_cov.to_csv(out / "question_coverage.csv", index=False)
        if not repo_cov.empty:
            greedy_max = int(repo_cov.loc[repo_cov.method == "greedy_coverage", "tags_covered"].max())
            score_max = int(repo_cov.loc[repo_cov.method == "top_score", "tags_covered"].max())
            im_summary["question_coverage"] = {
                "k": int(im_k),
                "total_unique_tags": int(edges.tag.nunique()),
                "greedy_tags_covered": greedy_max,
                "top_score_tags_covered": score_max,
            }

    lp_summary, temporal_summary = None, None
    if not skip_temporal:
        lp_eval, lp_top, lp_summary = run_link_prediction(
            edges, repos, G, topic_graph, membership=membership,
            min_frequency=min_frequency, max_topics=max_topics,
            min_shared=min_shared, min_jaccard=min_jaccard,
        )
        lp_eval.to_csv(out / "link_prediction_eval.csv", index=False)
        lp_top.to_csv(out / "link_prediction_top.csv", index=False)

        temp_summary_df, temp_topics_df, temporal_summary = run_temporal_evolution(
            edges, repos, topic_graph,
            min_frequency=min(8, min_frequency), max_topics=max_topics,
            min_shared=min(2, min_shared), min_jaccard=min_jaccard,
        )
        temp_summary_df.to_csv(out / "temporal_summary.csv", index=False)
        temp_topics_df.to_csv(out / "temporal_topics.csv", index=False)

    summary.update({
        "source": manifest.get("source"),
        "cleaning": manifest.get("cleaning"),
        "question_count": int(len(repos)),
        "bipartite_edges": int(len(edges)),
        "all_unique_tags": int(edges.tag.nunique()),
        "algorithm": method,
        "algorithm_key": algorithm,
        "modularity": float(quality),
        "louvain_modularity": louvain["modularity"],
        "community_count": len(communities),
        "question_community_covered": int((repo_communities.community != 0).sum()),
        "question_community_unclassified": int((repo_communities.community == 0).sum()),
        "question_community_assignment": "dominant tag-community vote; 0 = unclassified, with confidence and coverage",
        "comparisons": comparison_rows,
        "algorithm_results": {
            run["algorithm"]: {
                "status": run["status"],
                "details": run["details"]
            } for run in runs
        },
        "influence": im_summary,
        "link_prediction": lp_summary,
        "temporal": temporal_summary,
        "filters": dict(
            min_frequency=min_frequency,
            max_topics=max_topics,
            min_shared=min_shared,
            min_jaccard=min_jaccard
        ),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "interpretation": {
            "topic_network": "topic pairs co-occur in same repositories; Jaccard edge weight",
            "HITS": "on directed bipartite Repo -> Topic network (repo hub; topic authority)",
            "community": f"{method} on TOPIC network; not a causal or developer network",
            "influence_maximization": "Weighted Cascade IC/LT diffusion on topic co-occurrence graph and bipartite repo maximum coverage; structural reach, not temporal user propagation",
            "link_prediction": "Temporal holdout on Topic-Topic graph (nodes = topics, edges = shared repositories); evaluates future co-occurrence emergence",
            "temporal": "Chronological Topic-Topic network snapshots grouped by repository created_at year",
            "sampling": "topic-seeded + minimum stars + high-star ranking, not representative",
        },
    })

    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser(description="Analyze Repository–Topic SNA graphs")
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--out", default="data/analysis")
    ap.add_argument("--min-frequency", type=int, default=12)
    ap.add_argument("--max-topics", type=int, default=250)
    ap.add_argument("--min-shared", type=int, default=3)
    ap.add_argument("--min-jaccard", type=float, default=.015)
    ap.add_argument(
        "--algorithm",
        choices=ALGORITHMS,
        default="louvain",
        help="Partition used for legacy topic_network.gexf and dashboard files"
    )
    ap.add_argument("--gn-max-removals", type=int, default=None,
                    help="Optional edge-removal cap for bounded GN (default: exhaustive via igraph)")
    ap.add_argument("--gn-seconds", type=float, default=30.0)
    ap.add_argument("--im-k", type=int, default=10, help="Seed set size k for Influence Maximization")
    ap.add_argument("--im-mc", type=int, default=100, help="Monte Carlo realizations for IC/LT")
    ap.add_argument("--skip-influence", action="store_true", help="Skip Influence Maximization step")
    ap.add_argument("--skip-temporal", action="store_true", help="Skip Link Prediction and Temporal Evolution step")
    a = ap.parse_args()

    analyze(
        a.processed,
        a.out,
        a.min_frequency,
        a.max_topics,
        a.min_shared,
        a.min_jaccard,
        a.algorithm,
        a.gn_max_removals,
        a.gn_seconds,
        a.im_k,
        a.im_mc,
        a.skip_influence,
        a.skip_temporal,
    )


if __name__ == "__main__":
    main()
