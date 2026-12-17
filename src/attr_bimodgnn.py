"""Attr-BiModGNN v2 integration: Barber's Q_bip, artifact loader, and optional PyTorch model."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


def compute_q_bip_hard(u_idx, v_idx, pred_u, pred_v, num_u, num_v):
    """Barber's Bipartite Modularity Q_bip for hard co-clustering assignments."""
    u = np.asarray(u_idx, dtype=np.int64)
    v = np.asarray(v_idx, dtype=np.int64)
    pu = np.asarray(pred_u, dtype=np.int64)
    pv = np.asarray(pred_v, dtype=np.int64)
    if len(u) == 0:
        return 0.0
    k = int(max(pu.max(initial=0), pv.max(initial=0))) + 1
    m_f = float(len(u))
    intra = float(np.count_nonzero(pu[u] == pv[v]))
    d_u = np.bincount(u, minlength=num_u).astype(np.float64)
    d_v = np.bincount(v, minlength=num_v).astype(np.float64)
    s_u = np.bincount(pu, weights=d_u, minlength=k)
    s_v = np.bincount(pv, weights=d_v, minlength=k)
    return float((intra / m_f) - np.dot(s_u / m_f, s_v / m_f))


def evaluate_projection_q_bip(edges, topic_communities, question_communities):
    """Compute Barber's Q_bip on the bipartite subgraph induced by classified tags/questions."""
    t_map = dict(zip(topic_communities["topic"], topic_communities["community"]))
    q_map = dict(zip(question_communities["question_id"], question_communities["community"]))
    sub = edges[edges["tag"].isin(t_map) & edges["question_id"].isin(q_map)].copy()
    sub = sub[sub["question_id"].map(q_map) > 0]
    if sub.empty:
        return 0.0
    questions = sub["question_id"].unique()
    tags = sub["tag"].unique()
    q_idx = {qid: i for i, qid in enumerate(questions)}
    t_idx = {tag: j for j, tag in enumerate(tags)}
    u = sub["question_id"].map(q_idx).to_numpy(dtype=np.int64)
    v = sub["tag"].map(t_idx).to_numpy(dtype=np.int64)
    pred_u = np.array([int(q_map[qid]) - 1 for qid in questions], dtype=np.int64)
    pred_v = np.array([int(t_map[tag]) - 1 for tag in tags], dtype=np.int64)
    return round(compute_q_bip_hard(u, v, pred_u, pred_v, len(questions), len(tags)), 5)


def load_attr_bimodgnn_bundle(analysis_dir, expected_source=None):
    """Load saved Attr-BiModGNN v2 artifacts (Stack Overflow or Hugging Face) from analysis/attr_bimodgnn/."""
    root = Path(analysis_dir) / "attr_bimodgnn"
    candidates = [
        ("so_attr_bimodgnn_results.json", "so_baseline_comparison.csv", "so_co_clusters_summary.csv", "so_attr_bimodgnn_final.pt", "so_block_matrix.csv"),
        ("hf_attr_bimodgnn_demo_results.json", "hf_baseline_comparison.csv", "hf_co_clusters_summary.csv", "hf_attr_bimodgnn_final.pt", "hf_block_matrix.csv"),
    ]
    for res_name, cmp_name, cls_name, ckpt_name, blk_name in candidates:
        res_file, cls_file = root / res_name, root / cls_name
        if not (res_file.exists() and cls_file.exists()):
            continue
        results = json.loads(res_file.read_text(encoding="utf-8"))
        bundle_source = results.get("dataset_source", "huggingface_api")
        if expected_source and bundle_source != expected_source:
            continue
        cmp_file, ckpt_file, blk_file = root / cmp_name, root / ckpt_name, root / blk_name
        return {
            "results": results,
            "comparison": pd.read_csv(cmp_file) if cmp_file.exists() else pd.DataFrame(),
            "clusters": pd.read_csv(cls_file),
            "block_matrix": pd.read_csv(blk_file, index_col=0) if blk_file.exists() else pd.DataFrame(),
            "checkpoint_exists": ckpt_file.exists(),
            "checkpoint_path": str(ckpt_file),
        }
    return None


def predict_cold_start_preview(title_or_name, hint_or_desc, clusters_df):
    """Lightweight keyword-overlap co-cluster matcher for instant Cold-Start preview without loading MiniLM in Streamlit.

    shortcut: lexical token match against Top Tags/Questions of each cluster; upgrade to
    full neural MiniLM + AttrBiModGNNv2.predict_cold_start_u() when GPU inference is enabled in-app.
    """
    raw = f"{title_or_name} {hint_or_desc}".lower()
    tokens = {tok for tok in raw.replace("/", " ").replace("-", " ").replace("_", " ").replace(":", " ").replace("|", " ").split() if len(tok) >= 2}
    count_col = "Questions" if "Questions" in clusters_df.columns else "Models"
    entity_col = "Top Questions" if "Top Questions" in clusters_df.columns else "Top Models"
    scored = []
    for _, row in clusters_df.iterrows():
        tag_str = str(row.get("Top Tags", "")).lower()
        ent_str = str(row.get(entity_col, "")).lower()
        tag_tokens = {t.strip() for t in tag_str.split(",") if t.strip()}
        split_tokens = {w for t in tag_tokens for w in t.replace("-", " ").split() if len(w) >= 2}
        ent_tokens = {w for w in ent_str.replace("/", " ").replace("-", " ").replace(",", " ").split() if len(w) >= 2}
        exact_hits = sum(2.5 for t in tag_tokens if t in raw)
        part_hits = len(tokens & split_tokens) * 1.2 + len(tokens & ent_tokens) * 0.5
        score = exact_hits + part_hits
        scored.append((score, int(row["Cluster"]), int(row.get(count_col, 0)), tag_str))
    scored.sort(key=lambda item: (-item[0], -item[2]))
    total = sum(s for s, _, _, _ in scored[:4]) or 1.0
    out = []
    for s, cid, n_cnt, tags_s in scored[:3]:
        out.append({
            "Cluster": cid,
            "Score": round(s, 2),
            "Confidence": round(s / total, 3) if s > 0 else 0.0,
            count_col: n_cnt,
            "Top Tags": tags_s,
        })
    return pd.DataFrame(out)


def build_attr_bimodgnn_model(svd_dim, attr_u_dim, attr_v_dim, k=16, hidden_dim=128, num_layers=2, dropout=0.3, tau=1.0, svd_drop_prob=0.2):
    """Instantiate the exact AttrBiModGNNv2 PyTorch architecture (requires torch)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class GatedFusionInput(nn.Module):
        def __init__(self, s_dim, a_dim, h_dim, drop_p=0.2):
            super().__init__()
            self.proj_svd = nn.Linear(s_dim, h_dim)
            self.proj_attr = nn.Linear(a_dim, h_dim)
            self.ln_svd = nn.LayerNorm(h_dim)
            self.ln_attr = nn.LayerNorm(h_dim)
            self.gate = nn.Linear(2 * h_dim, h_dim)
            self.out_ln = nn.LayerNorm(h_dim)
            self.svd_drop_prob = float(drop_p)

        def forward(self, x_svd, x_attr):
            h_attr = self.ln_attr(F.relu(self.proj_attr(x_attr)))
            if x_svd is None:
                return self.out_ln(h_attr), torch.zeros_like(h_attr)
            h_svd = self.ln_svd(F.relu(self.proj_svd(x_svd)))
            if self.training and self.svd_drop_prob > 0.0:
                keep = (torch.rand((h_svd.shape[0], 1), device=h_svd.device) >= self.svd_drop_prob).to(h_svd.dtype)
                h_svd = h_svd * keep
            g = torch.sigmoid(self.gate(torch.cat([h_svd, h_attr], dim=-1)))
            return self.out_ln(g * h_svd + (1.0 - g) * h_attr), g

    class BipartiteResidualLayer(nn.Module):
        def __init__(self, h_dim, drop=0.3):
            super().__init__()
            self.lin_u = nn.Linear(2 * h_dim, h_dim)
            self.lin_v = nn.Linear(2 * h_dim, h_dim)
            self.ln_u = nn.LayerNorm(h_dim)
            self.ln_v = nn.LayerNorm(h_dim)
            self.dropout = float(drop)

        def forward(self, h_u, h_v, a_sym, a_sym_t):
            msg_u = torch.sparse.mm(a_sym, h_v)
            msg_v = torch.sparse.mm(a_sym_t, h_u)
            upd_u = F.dropout(F.relu(self.lin_u(torch.cat([h_u, msg_u], dim=-1))), p=self.dropout, training=self.training)
            upd_v = F.dropout(F.relu(self.lin_v(torch.cat([h_v, msg_v], dim=-1))), p=self.dropout, training=self.training)
            return self.ln_u(h_u + upd_u), self.ln_v(h_v + upd_v)

    class AttrBiModGNNv2(nn.Module):
        def __init__(self):
            super().__init__()
            self.tau = float(tau)
            self.in_u = GatedFusionInput(svd_dim, attr_u_dim, hidden_dim, drop_p=svd_drop_prob)
            self.in_v = GatedFusionInput(svd_dim, attr_v_dim, hidden_dim, drop_p=svd_drop_prob)
            self.layers = nn.ModuleList([BipartiteResidualLayer(hidden_dim, drop=dropout) for _ in range(num_layers)])
            self.head_u = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, k))
            self.head_v = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, k))

        def forward(self, x_attr_u, x_attr_v, a_sym, a_sym_t, x_svd_u, x_svd_v):
            h_u, g_u = self.in_u(x_svd_u, x_attr_u)
            h_v, g_v = self.in_v(x_svd_v, x_attr_v)
            for layer in self.layers:
                h_u, h_v = layer(h_u, h_v, a_sym, a_sym_t)
            return F.softmax(self.head_u(h_u) / self.tau, dim=-1), F.softmax(self.head_v(h_v) / self.tau, dim=-1), {
                "gate_u": float(g_u.detach().mean()), "gate_v": float(g_v.detach().mean()),
            }

        @torch.no_grad()
        def predict_cold_start_u(self, x_attr_u):
            self.eval()
            h_u, _ = self.in_u(None, x_attr_u)
            zeros = torch.zeros_like(h_u)
            for layer in self.layers:
                h_u = layer.ln_u(h_u + F.relu(layer.lin_u(torch.cat([h_u, zeros], dim=-1))))
            return F.softmax(self.head_u(h_u) / self.tau, dim=-1)

    return AttrBiModGNNv2()
