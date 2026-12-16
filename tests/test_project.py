import json
import tempfile
import unittest
from pathlib import Path

import networkx as nx
import pandas as pd

from src.analyze import (analyze, assign_repository_communities, bipartite_hits,
                         detect_communities, girvan_newman_communities,
                         leiden_communities, network_metrics, run_community_algorithms,
                         topic_graph)
from src.attr_bimodgnn import compute_q_bip_hard, predict_cold_start_preview
from src.crawl_so import crawl_slice
from src.demo import generate
from src.influence import (build_diffusion_graph, celf, run_repo_coverage,
                           run_topic_influence, simulate_lt)
from src.prepare import MIN_SCORE, MIN_VIEWS, clean_tags, transform
from src.repo_graph import RepositoryGraphService
from src.repo_ranking import METHODS, rank_repositories
from src.storage import connect
from src.temporal_link import (precision_at_k, roc_auc_score_fast,
                               run_link_prediction, run_temporal_evolution)


class TestStackOverflowSNA(unittest.TestCase):
    def test_tag_cleaning_keeps_stackoverflow_tech_tags(self):
        cleaned = clean_tags('["Python", "C#", "c++", ".NET", "node.js", "asp.net-core", "bad tag", "c#"]')
        self.assertEqual(cleaned, [".net", "asp.net-core", "c#", "c++", "node.js", "python"])

    def test_graph_and_hits(self):
        edges = pd.DataFrame({
            "question_id": [1, 1, 2, 2, 3, 3],
            "tag": ["python", "ai", "python", "ml", "python", "ai"],
        })
        G = topic_graph(edges, min_frequency=1, max_topics=30, min_shared=1, min_jaccard=0)
        self.assertEqual(G.number_of_nodes(), 3)
        self.assertEqual(G.number_of_edges(), 2)
        hubs, authorities = bipartite_hits(edges)
        self.assertEqual(len(hubs), 3)
        self.assertEqual(len(authorities), 3)
        self.assertAlmostEqual(authorities.authority_score.sum(), 1, places=6)
        table, summary = network_metrics(G)
        self.assertEqual(len(table), 3)
        self.assertEqual(summary["giant_component_nodes"], 3)
        groups, method, modularity, comparisons = detect_communities(G)
        self.assertEqual(sum(len(s) for s in groups), 3)

    def test_girvan_newman_recomputes_bridge_and_reports_boundary(self):
        graph = nx.disjoint_union(nx.complete_graph(3), nx.complete_graph(3))
        graph.add_edge(2, 3, weight=1)
        graph = nx.relabel_nodes(graph, str)
        groups, score, status, details = girvan_newman_communities(graph, max_removals=1, seconds=10)
        self.assertEqual(status, "TRUNCATED")
        self.assertEqual(details["removals"], 1)
        self.assertEqual(len(groups), 2)
        self.assertGreater(score, 0)
        self.assertEqual(details["trace"][1]["removed_edge"], ["2", "3"])

        full_groups, full_score, full_status, _ = girvan_newman_communities(graph, max_removals=None)
        self.assertEqual(full_status, "COMPLETED")
        self.assertEqual(len(full_groups), 2)
        self.assertAlmostEqual(full_score, score, places=6)

    def test_community_algorithms_handle_edgeless_and_leiden_status(self):
        graph = nx.empty_graph(["a", "b"])
        runs = {run["algorithm"]: run for run in run_community_algorithms(graph)}
        self.assertEqual(set(runs), {"louvain", "leiden", "girvan_newman", "label_propagation"})
        self.assertTrue(all(run["status"] == "COMPLETED" for run in runs.values()))
        self.assertTrue(all(len(run["groups"]) == 2 for run in runs.values()))
        graph = nx.Graph()
        graph.add_edge("a", "b", weight=1)
        groups, score, status, _ = leiden_communities(graph)
        self.assertIn(status, {"COMPLETED", "UNAVAILABLE"})
        if status == "COMPLETED":
            self.assertEqual(set().union(*groups), {"a", "b"})
            self.assertIsInstance(score, float)

    def test_analyze_writes_each_algorithm_partition(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            processed, output = base / "processed", base / "analysis"
            processed.mkdir()
            pd.DataFrame({
                "question_id": [1, 1, 2, 2, 3, 3],
                "tag": ["a", "b", "a", "c", "d", "e"],
            }).to_csv(processed / "question_tags.csv", index=False)
            pd.DataFrame({
                "question_id": [1, 2, 3], "title": ["Q1", "Q2", "Q3"],
                "url": ["", "", ""], "primary_tag": ["python"] * 3, "score": [10, 20, 30],
                "view_count": [1000, 2000, 3000],
            }).to_csv(processed / "questions.csv", index=False)
            (processed / "manifest.json").write_text(json.dumps({"source": "synthetic"}), encoding="utf-8")
            summary = analyze(processed, output, min_frequency=1, min_shared=1, min_jaccard=0,
                              algorithm="leiden", gn_max_removals=5, gn_seconds=5)
            self.assertEqual(summary["algorithm_key"], "leiden")
            self.assertTrue((output / "community_comparisons.csv").exists())
            self.assertTrue((output / "influence_curves.csv").exists())
            self.assertTrue((output / "influence_seeds.csv").exists())
            self.assertTrue((output / "question_coverage.csv").exists())
            self.assertTrue((output / "link_prediction_eval.csv").exists())
            self.assertTrue((output / "link_prediction_top.csv").exists())
            self.assertTrue((output / "temporal_summary.csv").exists())
            self.assertTrue((output / "temporal_topics.csv").exists())
            for key in ("louvain", "leiden", "girvan_newman", "label_propagation"):
                self.assertTrue((output / f"topic_communities_{key}.csv").exists())
                self.assertTrue((output / f"question_communities_{key}.csv").exists())
                self.assertTrue((output / f"topic_network_{key}.gexf").exists())

    def test_question_community_assignment(self):
        edges = pd.DataFrame({
            "question_id": [1, 1, 1, 2, 2, 3],
            "tag": ["python", "pandas", "reactjs", "javascript", "reactjs", "unmapped"],
        })
        questions = pd.DataFrame({
            "question_id": [1, 2, 3], "title": ["Q1", "Q2", "Q3"],
            "url": ["", "", ""], "primary_tag": ["python", "javascript", "Unknown"],
            "score": [10, 20, 30], "view_count": [1000, 2000, 3000],
        })
        result = assign_repository_communities(edges, questions, {
            "python": 1, "pandas": 1, "reactjs": 2, "javascript": 2
        }).set_index("question_id")
        self.assertEqual(result.loc[1, "community"], 1)
        self.assertAlmostEqual(result.loc[1, "community_confidence"], 2 / 3, places=4)
        self.assertEqual(result.loc[2, "community"], 2)
        self.assertEqual(result.loc[3, "community"], 0)
        self.assertEqual(result.loc[3, "tag_coverage"], 0)

    def test_stackoverflow_crawler_checkpoint(self):
        class FakeSOClient:
            def __init__(self):
                self.quota_remaining = 250
                self.items = [{
                    "question_id": i,
                    "title": f"How to use C# &amp; .NET #{i}",
                    "link": f"https://stackoverflow.com/questions/{i}",
                    "tags": ["c#", ".net", "python"],
                    "score": 15,
                    "view_count": 1200,
                    "answer_count": 2,
                    "is_answered": True,
                    "creation_date": 1704067200,
                    "last_activity_date": 1704153600,
                } for i in range(1, 151)]

            def fetch_page(self, from_ts, to_ts, page=1, pagesize=100, min_score=5):
                offset = (page - 1) * pagesize
                chunk = self.items[offset:offset + pagesize]
                return {"items": chunk, "has_more": offset + pagesize < len(self.items), "quota_remaining": 249}

        with tempfile.TemporaryDirectory() as tmp:
            conn = connect(Path(tmp) / "so.db")
            client = FakeSOClient()
            self.assertTrue(crawl_slice(client, conn, "2024", "2024-01-01", "2025-01-01", min_score=5, max_pages=5))
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM questions").fetchone()[0], 150)
            title = conn.execute("SELECT title FROM questions WHERE question_id=1").fetchone()[0]
            self.assertEqual(title, "How to use C# & .NET #1")
            self.assertFalse(crawl_slice(client, conn, "2024", "2024-01-01", "2025-01-01", min_score=5, max_pages=5))
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM completed_queries").fetchone()[0], 1)
            conn.close()

    def test_pipeline_demo(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            db = base / "demo.db"
            generate(db, 100)
            conn = connect(db)
            raw = pd.read_sql_query("SELECT * FROM questions", conn)
            conn.close()
            questions, edges = transform(raw)
            self.assertGreater(len(questions), 0)
            self.assertEqual(set(edges.question_id), set(questions.question_id))
            self.assertTrue((questions.score >= MIN_SCORE).all())
            self.assertTrue((questions.view_count >= MIN_VIEWS).all())
            self.assertIn("python", set(edges.tag))

    def test_cleaning_thresholds_and_tags(self):
        raw = pd.DataFrame([
            (1, "Q1", "python", MIN_SCORE, MIN_VIEWS, '["python", "c#"]'),
            (2, "Q2", "go", MIN_SCORE - 1, MIN_VIEWS, '["go"]'),
            (3, "Q3", "go", MIN_SCORE, MIN_VIEWS - 1, '["go"]'),
            (4, "Q4", "go", MIN_SCORE, MIN_VIEWS, '[]'),
        ], columns=["question_id", "title", "primary_tag", "score", "view_count", "tags_json"])
        audit = {}
        questions, edges = transform(raw, audit=audit)
        self.assertEqual(questions.question_id.tolist(), [1])
        self.assertEqual(edges.tag.tolist(), ["c#", "python"])
        self.assertEqual(sum(audit.values()), 3)

    def test_diffusion_graph_weighted_cascade(self):
        G = nx.Graph()
        G.add_edge("a", "b", weight=0.6)
        G.add_edge("c", "b", weight=0.4)
        DG = build_diffusion_graph(G)
        in_sum = sum(d["prob"] for _, _, d in DG.in_edges("b", data=True))
        self.assertAlmostEqual(in_sum, 1.0, places=6)
        self.assertAlmostEqual(DG["a"]["b"]["prob"], 0.6, places=6)
        self.assertAlmostEqual(DG["c"]["b"]["prob"], 0.4, places=6)

    def test_diffusion_graph_conditional_mode(self):
        G = nx.Graph()
        G.add_node("a", question_count=100)
        G.add_node("b", question_count=20)
        G.add_edge("a", "b", shared_questions=10, weight=0.1)
        DG = build_diffusion_graph(G, prob_mode="conditional", scale=0.5)
        self.assertAlmostEqual(DG["a"]["b"]["prob"], 0.05, places=6)
        self.assertAlmostEqual(DG["b"]["a"]["prob"], 0.25, places=6)
        self.assertGreaterEqual(simulate_lt(DG, ["b"], mc=20, seed=42), 1.0)

    def test_celf_covers_both_clusters_and_reproducible(self):
        G = nx.Graph()
        for i in range(1, 7):
            G.add_edge("a0", f"a{i}", weight=1.0)
        for i in range(1, 6):
            G.add_edge("b0", f"b{i}", weight=1.0)
        DG = build_diffusion_graph(G)
        steps_ic_1, _ = celf(DG, k=2, model="ic", mc=20, seed=42)
        steps_ic_2, _ = celf(DG, k=2, model="ic", mc=20, seed=42)
        self.assertEqual(steps_ic_1, steps_ic_2)
        self.assertEqual({s["seed"] for s in steps_ic_1}, {"a0", "b0"})
        self.assertAlmostEqual(steps_ic_1[-1]["expected_spread"], 13.0, places=4)
        self.assertGreaterEqual(simulate_lt(DG, ["a0", "b0"], mc=20, seed=42),
                                simulate_lt(DG, ["a0"], mc=20, seed=42))

    def test_topic_influence_and_question_coverage(self):
        edges = pd.DataFrame({
            "question_id": [1, 1, 1, 2, 2, 2, 3, 3, 3, 3],
            "tag": ["t1", "t2", "t3", "t1", "t2", "t3", "t4", "t5", "t6", "t7"],
        })
        questions = pd.DataFrame({
            "question_id": [1, 2, 3],
            "title": ["Q1", "Q2", "Q3"],
            "score": [500, 400, 10],
        })
        hubs = pd.DataFrame({"question_id": [1, 2, 3], "hub_score": [0.5, 0.4, 0.1]})
        cov = run_repo_coverage(edges, questions, hubs, k=2)
        greedy_k2 = int(cov[(cov.method == "greedy_coverage") & (cov.k == 2)]["tags_covered"].iloc[0])
        score_k2 = int(cov[(cov.method == "top_score") & (cov.k == 2)]["tags_covered"].iloc[0])
        self.assertEqual(greedy_k2, 7)
        self.assertGreater(greedy_k2, score_k2)

        G = topic_graph(edges, min_frequency=1, max_topics=10, min_shared=1, min_jaccard=0)
        metrics, _ = network_metrics(G)
        metrics["community"] = 1
        curves, seeds, im_summary = run_topic_influence(G, metrics, k=2, mc=15, seed=42)
        self.assertEqual(set(curves.model.unique()), {"ic", "lt"})
        self.assertEqual(im_summary["k"], 2)
        self.assertGreater(len(seeds), 0)

    def test_question_graph_by_tag_and_keyword(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "demo.db"
            generate(db, 120)
            svc = RepositoryGraphService(db)
            top_topic = svc.topics_by_count[0][0]
            g_topic = svc.graph_by_query("", "louvain", limit=15, topic=top_topic)
            self.assertEqual(g_topic["query_label"], f"Topic: {top_topic}")
            self.assertGreaterEqual(g_topic["metrics"]["nodes"], 2)
            self.assertTrue(all(top_topic in node["topics"] for node in g_topic["nodes"]))
            for edge in g_topic["edges"]:
                self.assertIn("shared_topics", edge)
                self.assertNotIn(top_topic, edge["shared_topics"])
            g_kw = svc.graph_by_query(top_topic[:4], "louvain", limit=15)
            self.assertGreaterEqual(g_kw["metrics"]["nodes"], 2)

            g_idf = svc.graph_by_query("", "louvain", limit=15, topic=top_topic,
                                       similarity="idf_cosine", backbone="mst_knn")
            self.assertEqual(g_idf["similarity_mode"], "idf_cosine")
            self.assertIn("bridges", g_idf["metrics"])
            self.assertTrue(all("betweenness" in n and "is_bridge" in n for n in g_idf["nodes"]))

            origin_id = g_idf["origins"][0]
            g_ppr = svc.graph(origin_id, "louvain", limit=15, similarity="idf_cosine",
                              backbone="mst_knn", expand_mode="ppr")
            self.assertEqual(g_ppr["origins"], [origin_id])
            self.assertGreaterEqual(g_ppr["metrics"]["nodes"], 2)

            self.assertIn("rrf", METHODS)
            q_df = pd.DataFrame([
                {"question_id": "1", "title": "Q1", "primary_tag": "python", "score": 1000, "view_count": 50000, "url": ""},
                {"question_id": "2", "title": "Q2", "primary_tag": "python", "score": 100, "view_count": 5000, "url": ""},
            ])
            edges_df = pd.DataFrame({"question_id": ["1", "1", "2"], "tag": ["python", "pandas", "python"]})
            hubs_df = pd.DataFrame({"question_id": ["1", "2"], "hub_score": [0.8, 0.2]})
            ranked = rank_repositories(q_df, edges_df, hubs_df, ("python",))
            self.assertIn("rrf", ranked.columns)
            self.assertGreater(float(ranked.loc[ranked.question_id == "1", "rrf"].iloc[0]),
                               float(ranked.loc[ranked.question_id == "2", "rrf"].iloc[0]))

    def test_link_prediction_and_temporal_evolution(self):
        self.assertAlmostEqual(roc_auc_score_fast([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]), 1.0, places=6)
        self.assertAlmostEqual(roc_auc_score_fast([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9]), 0.0, places=6)
        self.assertAlmostEqual(roc_auc_score_fast([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5]), 0.5, places=6)
        self.assertAlmostEqual(precision_at_k([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1], 2), 0.5, places=6)

        questions = pd.DataFrame({
            "question_id": ["1", "2", "3", "4", "5", "6"],
            "created_at": ["2022-01-10", "2022-02-10", "2022-03-10", "2022-04-10", "2024-05-10", "2024-06-10"],
        })
        edges = pd.DataFrame({
            "question_id": ["1", "1", "2", "2", "3", "3", "4", "4", "5", "5", "6", "6"],
            "tag": ["a", "b", "b", "c", "c", "d", "d", "e", "a", "c", "a", "c"],
        })
        G_full = topic_graph(edges, min_frequency=1, max_topics=20, min_shared=1, min_jaccard=0)
        eval_df, top_df, lp_summary = run_link_prediction(
            edges, questions, G_full, topic_graph,
            membership={"a": 1, "b": 1, "c": 1, "d": 2, "e": 2},
            min_frequency=1, max_topics=20, min_shared=1, min_jaccard=0, cutoff_year=2022, top_k=10,
        )
        self.assertEqual(lp_summary["cutoff_year"], 2022)
        self.assertEqual(lp_summary["positive_new_edges"], 1)
        self.assertEqual(len(eval_df), 5)
        self.assertGreaterEqual(lp_summary["best_roc_auc"], 0.8)
        self.assertGreater(len(top_df), 0)
        for row in top_df.itertuples(index=False):
            self.assertFalse(G_full.has_edge(row.topic_a, row.topic_b))

        temp_sum, temp_top, temp_meta = run_temporal_evolution(
            edges, questions, topic_graph,
            periods=[("2022", 2022, 2022), ("2024", 2024, 2024)],
            min_frequency=1, max_topics=20, min_shared=1, min_jaccard=0,
        )
        self.assertEqual(temp_meta["snapshots"], 2)
        self.assertEqual(temp_sum["period"].tolist(), ["2022", "2024"])
        self.assertIn("a", set(temp_top["topic"]))

    def test_attr_bimodgnn_q_bip_and_cold_start(self):
        u = [0, 0, 1, 1, 2, 2, 3, 3]
        v = [0, 1, 0, 1, 2, 3, 2, 3]
        q = compute_q_bip_hard(u, v, [0, 0, 1, 1], [0, 0, 1, 1], 4, 4)
        self.assertAlmostEqual(q, 0.5, places=6)

        clusters = pd.DataFrame([
            {"Cluster": 8, "Models": 4228, "Tags": 796, "Top Tags": "python, pandas, numpy", "Top Models (by downloads)": "How to use pandas"},
            {"Cluster": 4, "Models": 4464, "Tags": 902, "Top Tags": "reactjs, javascript, typescript", "Top Models (by downloads)": "React hooks guide"},
        ])
        pred = predict_cold_start_preview("pandas dataframe groupby", "python pandas", clusters)
        self.assertEqual(int(pred.iloc[0]["Cluster"]), 8)


if __name__ == "__main__":
    unittest.main()
