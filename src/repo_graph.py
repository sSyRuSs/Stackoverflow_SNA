"""Repository neighbourhoods from the crawler's SQLite database."""
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
import math
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import networkx as nx

from .analyze import girvan_newman_communities, leiden_communities, memberships, weighted_modularity
from .prepare import filter_questions, read_question_snapshot

ALGORITHMS = ("louvain", "leiden", "girvan_newman")
DEFAULT_LIMIT = 40
MAX_LIMIT = 80
MAX_ORIGINS = 3


def creation_date(value) -> date | None:
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


@dataclass(frozen=True)
class Repository:
    id: str
    name: str
    description: str
    url: str
    language: str
    stars: int
    topics: tuple[str, ...]
    created: date | None

    def public(self) -> dict[str, Any]:
        return {
            "id": self.id, "name": self.name, "description": self.description,
            "url": self.url, "language": self.language, "stars": self.stars,
            "topics": list(self.topics),
            "created_at": self.created.isoformat() if self.created else None,
        }


class RepositoryGraphService:
    """Loads one clean snapshot and produces bounded, deterministic ego graphs."""

    def __init__(self, database: str | Path):
        raw, self.source, _ = read_question_snapshot(database)
        self.raw_count = len(raw)
        rows, _ = filter_questions(raw)
        self.repositories = {}
        self.topic_index = defaultdict(set)
        for row in rows.itertuples(index=False):
            repo = Repository(str(row.question_id), row.title, row.body_excerpt or "",
                              row.url, row.primary_tag, int(row.score), tuple(row.tags),
                              creation_date(row.created_at))
            self.repositories[repo.id] = repo
            for topic in repo.topics:
                self.topic_index[topic].add(repo.id)
        self.topic_count = len(self.topic_index)
        self.topic_idf = {t: 1.0 / math.log1p(len(ids)) for t, ids in self.topic_index.items()}
        self.link_count = sum(map(len, self.topic_index.values()))
        self.by_stars = sorted(self.repositories.values(), key=lambda r: (-r.stars, r.name.casefold()))
        self.by_name = {repo.name.casefold(): repo for repo in self.by_stars}
        self.topics_by_count = sorted(
            ((topic, len(ids)) for topic, ids in self.topic_index.items()),
            key=lambda item: (-item[1], item[0]),
        )

    def search_topics(self, query: str = "", limit: int = 30) -> list[tuple[str, int]]:
        term = query.strip().casefold()
        if not term:
            return self.topics_by_count[:limit]
        exact = [item for item in self.topics_by_count if item[0] == term]
        prefix = [item for item in self.topics_by_count if item[0] != term and item[0].startswith(term)]
        contains = [item for item in self.topics_by_count if term in item[0] and not item[0].startswith(term)]
        return (exact + prefix + contains)[:limit]

    def search(self, query: str) -> list[Repository]:
        term = query.strip().casefold()
        if term.startswith(("https://", "http://")):
            try:
                url = urlsplit(term)
            except ValueError:
                return []
            if url.hostname in {"stackoverflow.com", "www.stackoverflow.com"}:
                parts = [p for p in url.path.strip("/").split("/") if p]
                if len(parts) >= 2 and parts[0] == "questions" and parts[1] in self.repositories:
                    return [self.repositories[parts[1]]]
                return []
            return []
        results = []
        if term in self.by_name:
            results.append(self.by_name[term])
        for repo in self.by_stars:
            if term and repo.name.casefold() == term:
                continue
            if (not term or term in repo.name.casefold() or term in repo.language.casefold()
                    or any(term in topic for topic in repo.topics)):
                results.append(repo)
                if len(results) == 20:
                    break
        return results

    def _pair_similarity(self, lt: set[str], rt: set[str], mode: str = "idf_cosine") -> float:
        common = lt & rt
        if not common:
            return 0.0
        if mode == "jaccard":
            return len(common) / len(lt | rt)
        # Adamic-Adar / IDF-weighted Cosine: rare shared topics weigh more than generic ones.
        num = sum(self.topic_idf.get(t, 1.0) ** 2 for t in common)
        norm_l = math.sqrt(sum(self.topic_idf.get(t, 1.0) ** 2 for t in lt))
        norm_r = math.sqrt(sum(self.topic_idf.get(t, 1.0) ** 2 for t in rt))
        return num / (norm_l * norm_r) if (norm_l and norm_r) else 0.0

    def _related(self, origins, limit, languages, years, *, similarity="idf_cosine", expand_mode="ppr"):
        origin_topics = [set(repo.topics) for repo in origins]
        origin_ids = {repo.id for repo in origins}

        def passes(repo: Repository) -> bool:
            if languages and repo.language not in languages:
                return False
            if years and (not repo.created or not years[0] <= repo.created.year <= years[1]):
                return False
            return True

        one_hop = set().union(*(self.topic_index[t] for topics in origin_topics for t in topics)) - origin_ids
        filtered_1hop = [self.repositories[cid] for cid in one_hop if passes(self.repositories[cid])]

        if expand_mode == "ppr" and filtered_1hop:
            # Cap local 2-hop bipartite pool for fast interactive Personalized PageRank.
            scored_1hop = sorted(
                filtered_1hop,
                key=lambda r: (-sum(self._pair_similarity(ot, set(r.topics), similarity) for ot in origin_topics), -r.stars, r.id),
            )[:220]
            pool = {r.id: r for r in scored_1hop}
            for repo in scored_1hop[:30]:
                for t in repo.topics:
                    if len(self.topic_index[t]) <= 400:
                        for cid in self.topic_index[t]:
                            if cid not in origin_ids and cid not in pool and len(pool) < 320:
                                cand = self.repositories[cid]
                                if passes(cand):
                                    pool[cid] = cand
            B = nx.Graph()
            for r in (*origins, *pool.values()):
                for t in r.topics:
                    B.add_edge(("r", r.id), ("t", t), weight=self.topic_idf.get(t, 1.0))
            restart = {("r", r.id): 1.0 / len(origins) for r in origins if ("r", r.id) in B}
            if restart:
                pr = nx.pagerank(B, alpha=0.85, personalization=restart, weight="weight", max_iter=100)
                raw_scores = [(pr.get(("r", r.id), 0.0), r) for r in pool.values()]
                max_pr = max((s for s, _ in raw_scores), default=0.0) or 1.0
                ranked = [(round(min(0.99, s / max_pr), 4), r) for s, r in raw_scores if s > 0]
                ranked.sort(key=lambda item: (-item[0], -item[1].stars, item[1].name.casefold(), item[1].id))
                return [(1.0, repo) for repo in origins] + ranked[:limit - len(origins)]

        ranked: list[tuple[float, Repository]] = []
        for candidate in filtered_1hop:
            topics = set(candidate.topics)
            score = sum(self._pair_similarity(origin, topics, similarity) for origin in origin_topics) / len(origins)
            ranked.append((round(score, 4), candidate))
        ranked.sort(key=lambda item: (-item[0], -item[1].stars, item[1].name.casefold(), item[1].id))
        return [(1.0, repo) for repo in origins] + ranked[:limit - len(origins)]

    @staticmethod
    def _partition(graph: nx.Graph, algorithm: str) -> tuple[list[set[str]], float, str]:
        if graph.number_of_edges() == 0:
            groups = [{node} for node in graph]
            return groups, 0.0, "COMPLETED"
        if algorithm == "louvain":
            groups = [set(group) for group in nx.community.louvain_communities(graph, weight="weight", seed=42)]
            return groups, weighted_modularity(graph, groups), "COMPLETED"
        if algorithm == "leiden":
            groups, modularity, status, _ = leiden_communities(graph, seed=42)
            if status == "UNAVAILABLE" or groups is None:
                raise RuntimeError("Leiden cần thư viện igraph và leidenalg.")
            return groups, float(modularity), status
        groups, modularity, status, _ = girvan_newman_communities(graph, max_removals=100, seconds=3.0)
        return groups, modularity, status

    def _build_graph(self, ranked: list[tuple[float, Repository]], origin_ids: tuple[str, ...],
                     algorithm: str, *, query_label: str | None = None,
                     exclude_topic: str | None = None, max_neighbors: int = 5,
                     similarity: str = "idf_cosine", backbone: str = "mst_knn") -> dict[str, Any]:
        selected = [repo for _, repo in ranked]
        scores = {repo.id: score for score, repo in ranked}
        graph = nx.Graph()
        for repo in selected:
            graph.add_node(repo.id)

        excluded = {exclude_topic} if exclude_topic else set()
        topic_sets = {repo.id: set(repo.topics) - excluded for repo in selected}
        candidate_edges: dict[tuple[str, str], tuple[float, list[str]]] = {}
        adj: dict[str, list[tuple[float, str]]] = defaultdict(list)
        for index, left in enumerate(selected):
            lt = topic_sets[left.id]
            for right in selected[index + 1:]:
                rt = topic_sets[right.id]
                common = sorted(lt & rt)
                if common:
                    weight = self._pair_similarity(lt, rt, similarity)
                    if weight > 0:
                        key = (left.id, right.id)
                        candidate_edges[key] = (round(weight, 8), common)
                        adj[left.id].append((weight, right.id))
                        adj[right.id].append((weight, left.id))

        # Keep top-k strongest neighbors per node (k-NN sparsification), optionally unioned with Kruskal MST backbone.
        kept: set[tuple[str, str]] = set()
        for node_id, nbrs in adj.items():
            nbrs.sort(key=lambda item: (-item[0], item[1]))
            for _, other_id in nbrs[:max_neighbors]:
                key = (node_id, other_id) if (node_id, other_id) in candidate_edges else (other_id, node_id)
                kept.add(key)

        mst_keys: set[tuple[str, str]] = set()
        if backbone == "mst_knn" and candidate_edges:
            G_cand = nx.Graph()
            for (u, v), (w, _) in candidate_edges.items():
                G_cand.add_edge(u, v, weight=w)
            for u, v in nx.maximum_spanning_edges(G_cand, weight="weight", data=False):
                key = (u, v) if (u, v) in candidate_edges else (v, u)
                mst_keys.add(key)
                kept.add(key)

        for left_id, right_id in sorted(kept):
            weight, common = candidate_edges[(left_id, right_id)]
            graph.add_edge(left_id, right_id, weight=weight, distance=1 / weight,
                           shared_topics=common, is_mst=(left_id, right_id) in mst_keys)

        groups, modularity, status = self._partition(graph, algorithm)
        labels = memberships(groups)
        betweenness = (
            nx.betweenness_centrality(graph, weight="distance", normalized=True)
            if graph.number_of_edges() > 0 else {n: 0.0 for n in graph}
        )
        origin_set = set(origin_ids)
        bridge_candidates = sorted(
            ((val, nid) for nid, val in betweenness.items() if val > 0 and nid not in origin_set),
            key=lambda item: (-item[0], item[1]),
        )
        bridge_ids = {nid for _, nid in bridge_candidates[:3]}
        seed_id = origin_ids[0] if origin_ids else selected[0].id
        if len(graph) <= 1:
            positions = {seed_id: (0.0, 0.0)}
        else:
            connected_nodes = [n for n in graph if graph.degree(n) > 0]
            isolated_nodes = [n for n in graph if graph.degree(n) == 0]
            positions = {}
            if connected_nodes:
                sub = graph.subgraph(connected_nodes)
                k_dist = 2.2 / (len(connected_nodes) ** 0.5)
                raw_pos = nx.spring_layout(sub, seed=42, weight="weight", k=k_dist, iterations=120, scale=1.0)
                xs = [float(p[0]) for p in raw_pos.values()]
                ys = [float(p[1]) for p in raw_pos.values()]
                min_x, max_x = min(xs), max(xs)
                min_y, max_y = min(ys), max(ys)
                span_x = (max_x - min_x) or 1.0
                span_y = (max_y - min_y) or 1.0
                # Spread connected component cleanly across [-0.88, 0.88] so outliers cannot squish the map.
                for nid, (px, py) in raw_pos.items():
                    nx_x = ((float(px) - min_x) / span_x) * 1.76 - 0.88
                    nx_y = ((float(py) - min_y) / span_y) * 1.64 - 0.84
                    positions[nid] = (nx_x, nx_y)
            for idx_iso, nid in enumerate(isolated_nodes):
                step = 1.6 / max(1, len(isolated_nodes))
                positions[nid] = (-0.8 + step * (idx_iso + 0.5), 0.92)
        _, paths = nx.multi_source_dijkstra(graph, origin_ids, weight="distance") if origin_ids else ({}, {})
        nodes = []
        for repo in selected:
            x, y = positions[repo.id]
            item = repo.public()
            item.update({"x": round((float(x) + 1) * 500, 2), "y": round((float(y) + 1) * 350, 2),
                         "community": int(labels.get(repo.id, 0)), "similarity": scores[repo.id],
                         "betweenness": round(float(betweenness.get(repo.id, 0.0)), 4),
                         "is_bridge": repo.id in bridge_ids,
                         "path": paths.get(repo.id, [repo.id])})
            nodes.append(item)
        return {
            "seed": seed_id, "origins": list(origin_ids), "query_label": query_label, "nodes": nodes,
            "similarity_mode": similarity, "backbone_mode": backbone,
            "edges": [{
                "source": str(left), "target": str(right),
                "weight": float(data["weight"]),
                "shared_topics": data.get("shared_topics", [])[:8],
                "is_mst": bool(data.get("is_mst", False)),
            } for left, right, data in graph.edges(data=True)],
            "metrics": {"nodes": graph.number_of_nodes(), "edges": graph.number_of_edges(),
                        "communities": len(groups), "modularity": round(float(modularity), 6),
                        "bridges": len(bridge_ids)},
            "status": status, "algorithm": algorithm, "source": self.source,
        }

    def graph_by_query(self, query: str, algorithm: str, limit: int = DEFAULT_LIMIT,
                       *, topic: str | None = None, languages=(), years=None,
                       similarity: str = "idf_cosine", backbone: str = "mst_knn",
                       expand_mode: str = "ppr") -> dict[str, Any]:
        """Build a repository similarity graph from a topic or name/keyword search."""
        if algorithm not in ALGORITHMS:
            raise ValueError("Thuật toán không hợp lệ.")
        if not 2 <= limit <= MAX_LIMIT:
            raise ValueError(f"Số nút phải từ 2 đến {MAX_LIMIT}.")

        def passes_filters(repo: Repository) -> bool:
            if languages and repo.language not in languages:
                return False
            if years and (not repo.created or not years[0] <= repo.created.year <= years[1]):
                return False
            return True

        chosen_topic = (topic or "").strip().casefold()
        term = query.strip().casefold()
        if not chosen_topic and term in self.topic_index:
            chosen_topic = term

        if chosen_topic:
            if chosen_topic not in self.topic_index:
                raise ValueError(f"Không tìm thấy topic `{chosen_topic}` trong dữ liệu.")
            matched = [self.repositories[rid] for rid in self.topic_index[chosen_topic]]
            matched = [repo for repo in matched if passes_filters(repo)]
            if not matched:
                raise ValueError(f"Không có repository nào thuộc topic `{chosen_topic}` thỏa bộ lọc.")
            matched.sort(key=lambda r: (-r.stars, r.name.casefold(), r.id))
            top = matched[:limit]
            max_stars = max(r.stars for r in top) or 1
            ranked = [(round(r.stars / max_stars, 4), r) for r in top]
            origin_ids = (top[0].id,)
            return self._build_graph(ranked, origin_ids, algorithm,
                                     query_label=f"Topic: {chosen_topic}", exclude_topic=chosen_topic,
                                     similarity=similarity, backbone=backbone)

        if not term:
            raise ValueError("Hãy nhập topic hoặc từ khóa tìm kiếm.")

        scored: list[tuple[int, int, Repository]] = []
        for repo in self.by_stars:
            if not passes_filters(repo):
                continue
            name_cf = repo.name.casefold()
            desc_cf = repo.description.casefold()
            if term == name_cf or any(term == t for t in repo.topics):
                tier = 3
            elif term in name_cf or any(term in t for t in repo.topics):
                tier = 2
            elif term in desc_cf or term in repo.language.casefold():
                tier = 1
            else:
                continue
            scored.append((tier, repo.stars, repo))

        if not scored:
            raise ValueError(f"Không tìm thấy repository phù hợp với `{query.strip()}`.")

        scored.sort(key=lambda item: (-item[0], -item[1], item[2].name.casefold(), item[2].id))
        direct = [item[2] for item in scored[:limit]]
        origin_ids = tuple(repo.id for repo in direct[:min(len(direct), MAX_ORIGINS)])
        if len(direct) < limit:
            # Expand sparse keyword matches with topic-related repositories so the graph stays informative.
            expanded = self._related(direct[:MAX_ORIGINS], limit, languages, years,
                                     similarity=similarity, expand_mode=expand_mode)
            seen = {repo.id for repo in direct}
            ranked = [(1.0, repo) for repo in direct] + [
                (score, repo) for score, repo in expanded if repo.id not in seen
            ][:limit - len(direct)]
        else:
            max_stars = max(r.stars for r in direct) or 1
            ranked = [(round(0.5 + 0.5 * (r.stars / max_stars), 4), r) for r in direct]
        return self._build_graph(ranked, origin_ids, algorithm, query_label=f"Tìm kiếm: {query.strip()}",
                                 similarity=similarity, backbone=backbone)

    def graph(self, repo_id: str, algorithm: str, limit: int = DEFAULT_LIMIT,
              *, extra_origins=(), languages=(), years=None,
              similarity: str = "idf_cosine", backbone: str = "mst_knn",
              expand_mode: str = "ppr") -> dict[str, Any]:
        if algorithm not in ALGORITHMS:
            raise ValueError("Thuật toán không hợp lệ.")
        if not 2 <= limit <= MAX_LIMIT:
            raise ValueError(f"Số nút phải từ 2 đến {MAX_LIMIT}.")
        origin_ids = tuple(dict.fromkeys((str(repo_id), *map(str, extra_origins))))
        if len(origin_ids) > min(limit, MAX_ORIGINS):
            raise ValueError(f"Chọn tối đa {min(limit, MAX_ORIGINS)} repo xuất phát.")
        if any(rid not in self.repositories for rid in origin_ids):
            raise ValueError("Repository không có trong database.")
        ranked = self._related([self.repositories[rid] for rid in origin_ids], limit, languages, years,
                               similarity=similarity, expand_mode=expand_mode)
        return self._build_graph(ranked, origin_ids, algorithm, query_label=self.repositories[origin_ids[0]].name,
                                 similarity=similarity, backbone=backbone)

    def topic_neighborhood_graph(self, query: str = "", algorithm: str = "louvain",
                                 limit: int = DEFAULT_LIMIT, *, topic: str | None = None,
                                 languages=(), years=None, max_neighbors: int = 5) -> dict[str, Any]:
        """Build a Topic-Topic ego graph where nodes are topics and edges are shared repositories."""
        if algorithm not in ALGORITHMS:
            raise ValueError("Thuật toán không hợp lệ.")
        if not 2 <= limit <= MAX_LIMIT:
            raise ValueError(f"Số nút phải từ 2 đến {MAX_LIMIT}.")

        if languages or years:
            active_repos = {
                rid: repo for rid, repo in self.repositories.items()
                if (not languages or repo.language in languages)
                and (not years or (repo.created and years[0] <= repo.created.year <= years[1]))
            }
            t_index: dict[str, set[str]] = defaultdict(set)
            for rid, repo in active_repos.items():
                for t in repo.topics:
                    t_index[t].add(rid)
        else:
            active_repos = self.repositories
            t_index = self.topic_index

        if not t_index:
            raise ValueError("Không có dữ liệu phù hợp với bộ lọc hiện tại.")

        chosen = (topic or "").strip().casefold()
        term = query.strip().casefold()
        if not chosen and term:
            if term in t_index:
                chosen = term
            else:
                matches = [t for t, _ in self.search_topics(term, limit=20) if t in t_index]
                if matches:
                    chosen = matches[0]
                else:
                    # Fall back to the most frequent topic among repositories whose name/description matches query.
                    counts: dict[str, int] = defaultdict(int)
                    for repo in active_repos.values():
                        if term in repo.name.casefold() or term in repo.description.casefold():
                            for t in repo.topics:
                                counts[t] += 1
                    if counts:
                        chosen = max(counts.items(), key=lambda item: (item[1], item[0]))[0]
        if not chosen:
            chosen = max(t_index.items(), key=lambda item: (len(item[1]), item[0]))[0]
        if chosen not in t_index:
            raise ValueError(f"Không tìm thấy topic phù hợp với `{query or topic}`.")

        center_rids = t_index[chosen]
        co_counts: dict[str, int] = defaultdict(int)
        for rid in center_rids:
            for t in active_repos[rid].topics:
                if t != chosen and t in t_index:
                    co_counts[t] += 1

        ranked_topics: list[tuple[float, int, str]] = []
        for t, shared in co_counts.items():
            union_size = len(center_rids) + len(t_index[t]) - shared
            sim = shared / union_size if union_size else 0.0
            ranked_topics.append((sim, shared, t))
        ranked_topics.sort(key=lambda item: (-item[0], -item[1], item[2]))

        selected_topics = [chosen] + [t for _, _, t in ranked_topics[:limit - 1]]
        sim_map = {chosen: 1.0, **{t: round(sim, 4) for sim, _, t in ranked_topics[:limit - 1]}}

        graph = nx.Graph()
        for t in selected_topics:
            graph.add_node(t)

        candidate_edges: dict[tuple[str, str], tuple[float, list[str]]] = {}
        adj: dict[str, list[tuple[float, str]]] = defaultdict(list)
        for idx_a, left_t in enumerate(selected_topics):
            left_set = t_index[left_t]
            for right_t in selected_topics[idx_a + 1:]:
                common = left_set & t_index[right_t]
                if common:
                    weight = len(common) / (len(left_set) + len(t_index[right_t]) - len(common))
                    key = (left_t, right_t)
                    candidate_edges[key] = (round(weight, 8), list(common))
                    adj[left_t].append((weight, right_t))
                    adj[right_t].append((weight, left_t))

        kept: set[tuple[str, str]] = set()
        for node_t, nbrs in adj.items():
            nbrs.sort(key=lambda item: (-item[0], item[1]))
            for _, other_t in nbrs[:max_neighbors]:
                key = (node_t, other_t) if (node_t, other_t) in candidate_edges else (other_t, node_t)
                kept.add(key)

        def top_repo_summaries(rids, cap=8):
            ordered = sorted((active_repos[r] for r in rids), key=lambda r: (-r.stars, r.name.casefold()))[:cap]
            return [{
                "name": r.name, "stars": r.stars, "language": r.language,
                "url": r.url, "description": r.description,
            } for r in ordered]

        for left_t, right_t in sorted(kept):
            weight, common_rids = candidate_edges[(left_t, right_t)]
            graph.add_edge(
                left_t, right_t, weight=weight, distance=1 / weight,
                shared_repos_count=len(common_rids),
                repositories=top_repo_summaries(common_rids, cap=8),
            )

        groups, modularity, status = self._partition(graph, algorithm)
        labels = memberships(groups)
        if len(graph) <= 1:
            positions = {chosen: (0.0, 0.0)}
        else:
            connected_nodes = [n for n in graph if graph.degree(n) > 0]
            isolated_nodes = [n for n in graph if graph.degree(n) == 0]
            positions = {}
            if connected_nodes:
                sub = graph.subgraph(connected_nodes)
                k_dist = 2.2 / (len(connected_nodes) ** 0.5)
                raw_pos = nx.spring_layout(sub, seed=42, weight="weight", k=k_dist, iterations=120, scale=1.0)
                xs = [float(p[0]) for p in raw_pos.values()]
                ys = [float(p[1]) for p in raw_pos.values()]
                span_x = (max(xs) - min(xs)) or 1.0
                span_y = (max(ys) - min(ys)) or 1.0
                min_x, min_y = min(xs), min(ys)
                for nid, (px, py) in raw_pos.items():
                    positions[nid] = (
                        ((float(px) - min_x) / span_x) * 1.76 - 0.88,
                        ((float(py) - min_y) / span_y) * 1.64 - 0.84,
                    )
            for idx_iso, nid in enumerate(isolated_nodes):
                step = 1.6 / max(1, len(isolated_nodes))
                positions[nid] = (-0.8 + step * (idx_iso + 0.5), 0.92)

        _, paths = nx.multi_source_dijkstra(graph, (chosen,), weight="distance")
        nodes = []
        for t in selected_topics:
            x, y = positions[t]
            rids = t_index[t]
            top_repos = top_repo_summaries(rids, cap=8)
            nodes.append({
                "id": t, "name": t, "repo_count": len(rids), "stars": len(rids),
                "language": f"{len(rids):,} câu hỏi", "created_at": None,
                "description": f"Tag `{t}` xuất hiện trong {len(rids):,} câu hỏi hợp lệ.",
                "url": f"https://stackoverflow.com/questions/tagged/{t}",
                "topics": [r["name"] for r in top_repos[:5]],
                "top_repos": top_repos,
                "x": round((float(x) + 1) * 500, 2), "y": round((float(y) + 1) * 350, 2),
                "community": int(labels.get(t, 0)), "similarity": sim_map[t],
                "path": paths.get(t, [t]),
            })
        return {
            "graph_mode": "topic_nodes_repo_edges",
            "seed": chosen, "origins": [chosen], "query_label": f"Topic: {chosen}",
            "nodes": nodes,
            "edges": [{
                "source": str(left), "target": str(right),
                "weight": float(data["weight"]),
                "shared_repos_count": int(data["shared_repos_count"]),
                "repositories": data["repositories"],
            } for left, right, data in graph.edges(data=True)],
            "metrics": {"nodes": graph.number_of_nodes(), "edges": graph.number_of_edges(),
                        "communities": len(groups), "modularity": round(float(modularity), 6)},
            "status": status, "algorithm": algorithm, "source": self.source,
        }


