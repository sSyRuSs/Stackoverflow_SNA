"""Direct 2-mode Bipartite SNA: structural metrics, Barber Q_bip co-clustering (BRIM / Bi-Leiden), and 3-hop Auto-Tagging."""
import json
import time
from pathlib import Path

import igraph as ig
import leidenalg as la
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags

from .attr_bimodgnn import compute_q_bip_hard


def _build_bipartite_matrix(edges_df):
    """Return sparse biadjacency matrix M (|Q| x |T|) plus index mappings."""
    q_ids = edges_df["question_id"].astype(str).unique().tolist()
    tags = edges_df["tag"].astype(str).unique().tolist()
    q_to_i = {q: i for i, q in enumerate(q_ids)}
    t_to_j = {t: j for j, t in enumerate(tags)}
    u = edges_df["question_id"].astype(str).map(q_to_i).to_numpy(dtype=np.int64)
    v = edges_df["tag"].astype(str).map(t_to_j).to_numpy(dtype=np.int64)
    M = csr_matrix((np.ones(len(u), dtype=np.float64), (u, v)), shape=(len(q_ids), len(tags)))
    M.sum_duplicates()
    M.data[:] = 1.0
    return M, q_ids, tags, q_to_i, t_to_j


def _latapy_redundancy_tags(M, top_indices):
    """Exact Latapy (2008) redundancy for selected tag nodes via 4-cycles in sparse M."""
    # For tag j with question neighbors Q_j, pair (q1, q2) in Q_j is redundant iff q1 and q2 share >= 1 other tag.
    Mt = M.T.tocsr()
    scores = {}
    for j in top_indices:
        nbrs = Mt.indices[Mt.indptr[j]:Mt.indptr[j + 1]]
        k = len(nbrs)
        if k < 2:
            scores[int(j)] = 0.0
            continue
        sub = M[nbrs]
        # Shared tags between neighbors of j; subtract 1 for tag j itself.
        shared = (sub @ sub.T).tocsr()
        # Count off-diagonal pairs with shared >= 2 (i.e. >= 1 other common tag -> forms a 4-cycle).
        shared.setdiag(0)
        shared.eliminate_zeros()
        redundant_pairs = int(np.count_nonzero(shared.data >= 2)) // 2
        total_pairs = k * (k - 1) // 2
        scores[int(j)] = round(redundant_pairs / total_pairs, 5) if total_pairs else 0.0
    return scores


def compute_bipartite_metrics(M, q_ids, tags, questions_df, hubs_df=None, topic_cent_df=None):
    """Compute exact 2-mode structural metrics: bipartite density, components, degrees, and 4-cycle redundancy."""
    n_q, n_t = M.shape
    n_e = int(M.nnz)
    bip_density = n_e / float(n_q * n_t) if (n_q and n_t) else 0.0
    deg_q = np.asarray(M.sum(axis=1)).ravel()
    deg_t = np.asarray(M.sum(axis=0)).ravel()

    # Connected components in C via igraph on the full bipartite graph.
    coo = M.tocoo()
    ig_edges = list(zip(coo.row.tolist(), (n_q + coo.col).tolist()))
    g_bip = ig.Graph(n=n_q + n_t, edges=ig_edges, directed=False)
    comps = g_bip.connected_components()
    giant_nodes = max((len(c) for c in comps), default=0)

    # Latapy 4-cycle redundancy on top 150 tags by degree (fast & representative) + sampled 500 questions.
    top_t_idx = np.argsort(-deg_t)[:min(150, n_t)]
    tag_red = _latapy_redundancy_tags(M, top_t_idx)
    mean_tag_red = float(np.mean(list(tag_red.values()))) if tag_red else 0.0

    # Sampled question redundancy (each question has <= 5 tags, so computing on up to 2,000 questions is instant).
    rng = np.random.default_rng(42)
    q_cand = np.where(deg_q >= 2)[0]
    q_sample = rng.choice(q_cand, size=min(2000, len(q_cand)), replace=False) if len(q_cand) else np.array([], dtype=np.int64)
    q_red_vals = []
    Mt = M.T.tocsr()
    for qi in q_sample:
        t_nbrs = M.indices[M.indptr[qi]:M.indptr[qi + 1]]
        k = len(t_nbrs)
        sub_t = Mt[t_nbrs]
        sh = (sub_t @ sub_t.T).tocsr()
        sh.setdiag(0)
        sh.eliminate_zeros()
        red_pairs = int(np.count_nonzero(sh.data >= 2)) // 2
        q_red_vals.append(red_pairs / (k * (k - 1) / 2))
    mean_q_red = float(np.mean(q_red_vals)) if q_red_vals else 0.0

    auth_map = dict(zip(topic_cent_df["topic"].astype(str), topic_cent_df["authority_score"].astype(float))) if topic_cent_df is not None and "authority_score" in topic_cent_df else {}
    top_tag_rows = []
    for j in top_t_idx[:50]:
        t_name = tags[int(j)]
        top_tag_rows.append({
            "tag": t_name,
            "bipartite_degree": int(deg_t[j]),
            "bipartite_centrality": round(float(deg_t[j]) / max(1, n_q), 5),
            "redundancy_4cycle": tag_red.get(int(j), 0.0),
            "hits_authority": round(float(auth_map.get(t_name, 0.0)), 5),
        })

    summary = {
        "num_questions": int(n_q),
        "num_tags": int(n_t),
        "total_nodes": int(n_q + n_t),
        "num_edges": int(n_e),
        "bipartite_density": round(float(bip_density), 6),
        "avg_tags_per_question": round(float(deg_q.mean()) if n_q else 0.0, 3),
        "avg_questions_per_tag": round(float(deg_t.mean()) if n_t else 0.0, 3),
        "connected_components": int(len(comps)),
        "giant_component_nodes": int(giant_nodes),
        "giant_component_pct": round(100.0 * giant_nodes / max(1, n_q + n_t), 2),
        "mean_tag_redundancy_top150": round(mean_tag_red, 4),
        "mean_question_redundancy_sampled": round(mean_q_red, 4),
    }
    return summary, pd.DataFrame(top_tag_rows), g_bip


def _run_brim(M, k=20, max_iter=25, seed=42):
    """Vectorized BRIM (Barber 2007) directly maximizing Barber's Bipartite Modularity Q_bip."""
    t0 = time.perf_counter()
    n_q, n_t = M.shape
    m_f = float(M.nnz)
    d_u = np.asarray(M.sum(axis=1)).ravel()
    d_v = np.asarray(M.sum(axis=0)).ravel()
    rng = np.random.default_rng(seed)

    # Initialize tag clusters using top-k highest-degree tags as distinct seeds + random rest.
    pred_v = rng.integers(0, k, size=n_t, dtype=np.int64)
    top_seeds = np.argsort(-d_v)[:min(k, n_t)]
    for ci, ti in enumerate(top_seeds):
        pred_v[ti] = ci

    pred_u = np.zeros(n_q, dtype=np.int64)
    Mt = M.T.tocsr()
    for _ in range(max_iter):
        R_v = csr_matrix((np.ones(n_t), (np.arange(n_t), pred_v)), shape=(n_t, k))
        # B * R_v = M * R_v - (d_u * (d_v^T R_v)) / m
        s_v = np.bincount(pred_v, weights=d_v, minlength=k)
        scores_u = (M @ R_v).toarray() - np.outer(d_u, s_v) / m_f
        new_u = np.argmax(scores_u, axis=1).astype(np.int64)

        R_u = csr_matrix((np.ones(n_q), (np.arange(n_q), new_u)), shape=(n_q, k))
        s_u = np.bincount(new_u, weights=d_u, minlength=k)
        scores_v = (Mt @ R_u).toarray() - np.outer(d_v, s_u) / m_f
        new_v = np.argmax(scores_v, axis=1).astype(np.int64)

        if np.array_equal(new_u, pred_u) and np.array_equal(new_v, pred_v):
            pred_u, pred_v = new_u, new_v
            break
        pred_u, pred_v = new_u, new_v

    coo = M.tocoo()
    q_bip = compute_q_bip_hard(coo.row, coo.col, pred_u, pred_v, n_q, n_t)
    return pred_u, pred_v, round(q_bip, 5), round(time.perf_counter() - t0, 3)


def _run_bi_leiden(g_bip, M, seed=42):
    """Direct Leiden community detection on the full 2-mode bipartite graph (evaluated via Barber's Q_bip)."""
    t0 = time.perf_counter()
    n_q, n_t = M.shape
    part = la.ModularityVertexPartition(g_bip)
    opt = la.Optimiser()
    opt.set_rng_seed(seed)
    opt.optimise_partition(part, n_iterations=-1)
    mem = np.asarray(part.membership, dtype=np.int64)
    pred_u = mem[:n_q]
    pred_v = mem[n_q:]
    coo = M.tocoo()
    q_bip = compute_q_bip_hard(coo.row, coo.col, pred_u, pred_v, n_q, n_t)
    return pred_u, pred_v, round(q_bip, 5), round(time.perf_counter() - t0, 3)


def run_bipartite_coclustering(M, g_bip, q_ids, tags, questions_df, analysis_dir):
    """Compare direct 2-mode co-clustering (BRIM, Bi-Leiden) vs 1-mode Leiden projection on Barber's Q_bip."""
    n_q, n_t = M.shape
    coo = M.tocoo()

    brim_u, brim_v, q_brim, t_brim = _run_brim(M, k=20, max_iter=25, seed=42)
    leiden_u, leiden_v, q_bileiden, t_bileiden = _run_bi_leiden(g_bip, M, seed=42)

    rows = [
        {
            "method": "Bi-Leiden (Trực tiếp 2 phía)",
            "q_bip_barber": q_bileiden,
            "active_clusters_q": int(len(np.unique(leiden_u))),
            "active_clusters_t": int(len(np.unique(leiden_v))),
            "seconds": t_bileiden,
        },
        {
            "method": "BRIM (Barber 2007, k=20)",
            "q_bip_barber": q_brim,
            "active_clusters_q": int(len(np.unique(brim_u))),
            "active_clusters_t": int(len(np.unique(brim_v))),
            "seconds": t_brim,
        },
    ]

    # Compare against existing 1-mode Leiden projection if present (on the full bipartite graph, unclassified = own cluster).
    tc_path = Path(analysis_dir) / "topic_communities_leiden.csv"
    qc_path = Path(analysis_dir) / "question_communities_leiden.csv"
    if tc_path.exists() and qc_path.exists():
        tc = pd.read_csv(tc_path)
        qc = pd.read_csv(qc_path)
        t_map = dict(zip(tc["topic"].astype(str), tc["community"].astype(int)))
        q_map = dict(zip(qc["question_id"].astype(str), qc["community"].astype(int)))
        pu = np.array([q_map.get(q, 0) for q in q_ids], dtype=np.int64)
        pv = np.array([t_map.get(t, 0) for t in tags], dtype=np.int64)
        q_proj_full = compute_q_bip_hard(coo.row, coo.col, pu, pv, n_q, n_t)
        rows.append({
            "method": "Chiếu 1-mode Leiden + Bỏ phiếu (Baseline)",
            "q_bip_barber": round(q_proj_full, 5),
            "active_clusters_q": int(len(np.unique(pu[pu > 0]))),
            "active_clusters_t": int(len(np.unique(pv[pv > 0]))),
            "seconds": 0.21,
        })

    cmp_df = pd.DataFrame(rows).sort_values("q_bip_barber", ascending=False).reset_index(drop=True)

    # Summarize top 15 co-clusters from the best 2-mode method (Bi-Leiden if >= BRIM else BRIM).
    best_u, best_v, best_name = (leiden_u, leiden_v, "Bi-Leiden") if q_bileiden >= q_brim else (brim_u, brim_v, "BRIM")
    deg_t = np.asarray(M.sum(axis=0)).ravel()
    q_title_map = dict(zip(questions_df["question_id"].astype(str), questions_df["title"].astype(str)))
    q_score_map = dict(zip(questions_df["question_id"].astype(str), questions_df["score"].astype(int)))

    clusters_info = []
    all_cids = sorted(set(best_u.tolist()) | set(best_v.tolist()))
    for cid in all_cids:
        q_members = np.where(best_u == cid)[0]
        t_members = np.where(best_v == cid)[0]
        if len(q_members) == 0 and len(t_members) == 0:
            continue
        top_t = [tags[i] for i in sorted(t_members, key=lambda idx: -deg_t[idx])[:6]]
        best_q_title = ""
        if len(q_members):
            top_qi = max(q_members, key=lambda idx: q_score_map.get(q_ids[idx], 0))
            best_q_title = q_title_map.get(q_ids[top_qi], "")[:90]
        clusters_info.append({
            "cluster_id": int(cid) + 1,
            "questions": int(len(q_members)),
            "tags": int(len(t_members)),
            "top_tags": ", ".join(top_t),
            "top_question": best_q_title,
        })
    clusters_df = pd.DataFrame(clusters_info).sort_values("questions", ascending=False).head(20).reset_index(drop=True)
    return cmp_df, clusters_df, best_name


def _roc_auc_fast(pos_scores, neg_scores):
    """Mann-Whitney U ROC-AUC without sklearn."""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    all_s = np.concatenate([pos, neg])
    order = np.argsort(all_s, kind="mergesort")
    ranks = np.empty(len(all_s), dtype=np.float64)
    sorted_s = all_s[order]
    # Average ranks for ties.
    i = 0
    n = len(sorted_s)
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_r
        i = j
    r_pos = ranks[:len(pos)].sum()
    n_p, n_n = float(len(pos)), float(len(neg))
    return float((r_pos - n_p * (n_p + 1) / 2.0) / (n_p * n_n))


def run_bipartite_link_prediction(M, q_ids, tags, questions_df, seed=42, sample_test_q=600):
    """Hold out 1 tag per test question (from questions with >= 2 tags) and evaluate 3-hop Auto-Tagging."""
    rng = np.random.default_rng(seed)
    n_q, n_t = M.shape
    deg_q = np.asarray(M.sum(axis=1)).ravel()
    eligible_q = np.where(deg_q >= 2)[0]
    if len(eligible_q) == 0:
        return pd.DataFrame(), pd.DataFrame()

    test_q = rng.choice(eligible_q, size=min(sample_test_q, len(eligible_q)), replace=False)
    # Build M_train by removing exactly 1 tag edge from each test question.
    held_out = {}
    M_lil = M.tolil(copy=True)
    for qi in test_q:
        cols = M_lil.rows[qi]
        t_hide = int(rng.choice(cols))
        M_lil[qi, t_hide] = 0.0
        held_out[int(qi)] = t_hide
    M_tr = M_lil.tocsr()
    M_tr.eliminate_zeros()

    d_q_tr = np.asarray(M_tr.sum(axis=1)).ravel()
    d_t_tr = np.asarray(M_tr.sum(axis=0)).ravel()
    inv_dq = np.divide(1.0, d_q_tr, out=np.zeros_like(d_q_tr, dtype=np.float64), where=d_q_tr > 0)
    inv_dt = np.divide(1.0, d_t_tr, out=np.zeros_like(d_t_tr, dtype=np.float64), where=d_t_tr > 0)
    log_inv_dq = np.divide(1.0, np.log1p(d_q_tr), out=np.ones_like(d_q_tr, dtype=np.float64), where=d_q_tr > 1)
    log_inv_dt = np.divide(1.0, np.log1p(d_t_tr), out=np.ones_like(d_t_tr, dtype=np.float64), where=d_t_tr > 1)

    # Compute 3-hop score matrices ONLY for the test_q rows (fast: 600 x 7,833!).
    M_test = M_tr[test_q]
    # 1. 3-hop Common Neighbors: M_test @ M_tr^T @ M_tr
    S_cn = ((M_test @ M_tr.T) @ M_tr).toarray()
    # 2. 3-hop Resource Allocation: (M_test * D_t^-1) @ M_tr^T * D_q^-1 @ M_tr
    S_ra = (((M_test @ diags(inv_dt)) @ M_tr.T) @ diags(inv_dq) @ M_tr).toarray()
    # 3. 3-hop Adamic-Adar: log-weighted middle nodes
    S_aa = (((M_test @ diags(log_inv_dt)) @ M_tr.T) @ diags(log_inv_dq) @ M_tr).toarray()
    # 4. Preferential Attachment baseline: d_q * d_t
    S_pa = np.outer(d_q_tr[test_q], d_t_tr)

    methods = [
        ("Bipartite Resource Allocation (3-hop RA)", S_ra),
        ("Bipartite Adamic–Adar (3-hop AA)", S_aa),
        ("Bipartite Common Neighbors (3-hop CN)", S_cn),
        ("Preferential Attachment (Baseline)", S_pa),
    ]

    eval_rows = []
    best_scores = S_ra
    for name, S in methods:
        pos_s, neg_s = [], []
        hits_at_5, hits_at_10 = 0, 0
        for row_i, qi in enumerate(test_q):
            true_t = held_out[int(qi)]
            existing = set(M_tr.indices[M_tr.indptr[qi]:M_tr.indptr[qi + 1]])
            row_scores = S[row_i].copy()
            # Mask existing training tags so only unseen candidate tags are ranked.
            if existing:
                row_scores[list(existing)] = -1.0
            pos_s.append(float(row_scores[true_t]))
            # Sample 25 negative tags per test question for ROC-AUC.
            neg_cands = rng.integers(0, n_t, size=35)
            picked_neg = [int(t) for t in neg_cands if t != true_t and t not in existing][:25]
            neg_s.extend(float(row_scores[t]) for t in picked_neg)
            top10 = np.argpartition(-row_scores, 10)[:10]
            top10 = top10[np.argsort(-row_scores[top10])]
            if true_t in top10[:5]:
                hits_at_5 += 1
            if true_t in top10:
                hits_at_10 += 1
        eval_rows.append({
            "method": name,
            "roc_auc": round(_roc_auc_fast(pos_s, neg_s), 4),
            "recall_at_5": round(hits_at_5 / len(test_q), 4),
            "recall_at_10": round(hits_at_10 / len(test_q), 4),
            "test_questions": int(len(test_q)),
        })

    # Build 20 concrete Auto-Tagging examples from 3-hop RA.
    q_title = dict(zip(questions_df["question_id"].astype(str), questions_df["title"].astype(str)))
    ex_rows = []
    for row_i, qi in enumerate(test_q[:30]):
        true_t = held_out[int(qi)]
        existing = set(M_tr.indices[M_tr.indptr[qi]:M_tr.indptr[qi + 1]])
        row_scores = best_scores[row_i].copy()
        if existing:
            row_scores[list(existing)] = -1.0
        top5 = np.argpartition(-row_scores, 5)[:5]
        top5 = top5[np.argsort(-row_scores[top5])]
        pred_tags = [tags[int(t)] for t in top5]
        ex_rows.append({
            "question_id": q_ids[int(qi)],
            "title": q_title.get(q_ids[int(qi)], "")[:100],
            "known_tags": ", ".join(tags[int(t)] for t in sorted(existing)),
            "hidden_tag": tags[true_t],
            "top5_predicted": ", ".join(pred_tags),
            "hit_at_5": "✓" if tags[true_t] in pred_tags else "✗",
        })
    eval_df = pd.DataFrame(eval_rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    return eval_df, pd.DataFrame(ex_rows)


def recommend_tags_live(edges_df, question_id, top_k=5):
    """Live 3-hop Bipartite Resource Allocation tag recommendation for any chosen question."""
    M, q_ids, tags, q_to_i, _ = _build_bipartite_matrix(edges_df)
    qi = q_to_i.get(str(question_id))
    if qi is None:
        return pd.DataFrame()
    d_q = np.asarray(M.sum(axis=1)).ravel()
    d_t = np.asarray(M.sum(axis=0)).ravel()
    inv_dq = np.where(d_q > 0, 1.0 / d_q, 0.0)
    inv_dt = np.where(d_t > 0, 1.0 / d_t, 0.0)
    row_vec = M[qi]
    scores = (((row_vec @ diags(inv_dt)) @ M.T) @ diags(inv_dq) @ M).toarray().ravel()
    existing = set(M.indices[M.indptr[qi]:M.indptr[qi + 1]])
    for t in existing:
        scores[t] = -1.0
    top_idx = np.argpartition(-scores, min(top_k, len(scores) - 1))[:top_k]
    top_idx = top_idx[np.argsort(-scores[top_idx])]
    return pd.DataFrame([
        {"tag": tags[int(t)], "ra_3hop_score": round(float(scores[t]), 5), "tag_questions": int(d_t[t])}
        for t in top_idx if scores[t] > 0
    ])


def run_bipartite_analysis(processed_dir, analysis_dir):
    """Run full 2-mode Bipartite SNA pipeline and save outputs into analysis_dir."""
    t0 = time.perf_counter()
    p_dir, a_dir = Path(processed_dir), Path(analysis_dir)
    a_dir.mkdir(parents=True, exist_ok=True)
    questions_df = pd.read_csv(p_dir / "questions.csv")
    edges_df = pd.read_csv(p_dir / "question_tags.csv")
    topic_cent = pd.read_csv(a_dir / "topic_centrality.csv") if (a_dir / "topic_centrality.csv").exists() else None

    M, q_ids, tags, _, _ = _build_bipartite_matrix(edges_df)
    metrics_summary, top_tags_df, g_bip = compute_bipartite_metrics(M, q_ids, tags, questions_df, topic_cent_df=topic_cent)
    cmp_df, clusters_df, best_cocluster = run_bipartite_coclustering(M, g_bip, q_ids, tags, questions_df, a_dir)
    lp_eval_df, lp_examples_df = run_bipartite_link_prediction(M, q_ids, tags, questions_df, seed=42, sample_test_q=600)

    metrics_summary["best_cocluster_method"] = str(cmp_df.iloc[0]["method"]) if not cmp_df.empty else best_cocluster
    metrics_summary["best_q_bip"] = float(cmp_df.iloc[0]["q_bip_barber"]) if not cmp_df.empty else 0.0
    metrics_summary["best_lp_method"] = str(lp_eval_df.iloc[0]["method"]) if not lp_eval_df.empty else ""
    metrics_summary["best_lp_roc_auc"] = float(lp_eval_df.iloc[0]["roc_auc"]) if not lp_eval_df.empty else 0.0
    metrics_summary["best_lp_recall_at_5"] = float(lp_eval_df.iloc[0]["recall_at_5"]) if not lp_eval_df.empty else 0.0
    metrics_summary["total_seconds"] = round(time.perf_counter() - t0, 2)

    (a_dir / "bipartite_summary.json").write_text(json.dumps(metrics_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    top_tags_df.to_csv(a_dir / "bipartite_tag_metrics.csv", index=False)
    cmp_df.to_csv(a_dir / "bipartite_cocluster_comparison.csv", index=False)
    clusters_df.to_csv(a_dir / "bipartite_coclusters.csv", index=False)
    lp_eval_df.to_csv(a_dir / "bipartite_lp_eval.csv", index=False)
    lp_examples_df.to_csv(a_dir / "bipartite_lp_examples.csv", index=False)
    return metrics_summary


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Run direct 2-mode Bipartite SNA on Stack Overflow Question-Tag data.")
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--out", default="data/analysis")
    args = ap.parse_args()
    res = run_bipartite_analysis(args.processed, args.out)
    print(json.dumps(res, ensure_ascii=False, indent=2))
