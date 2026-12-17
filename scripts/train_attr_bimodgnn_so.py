"""Train Attr-BiModGNN-v2 (Full) and V1_fair + Centering on real Stack Overflow Question-Tag data (GPU/CPU)."""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse import csr_matrix
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.attr_bimodgnn import build_attr_bimodgnn_model, compute_q_bip_hard


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _center_and_norm(mat: np.ndarray):
    mu = mat.mean(axis=0, keepdims=True)
    centered = mat - mu
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    centered = np.divide(centered, norms, out=np.zeros_like(centered), where=norms > 1e-12)
    return centered.astype(np.float32), mu.squeeze(0).astype(np.float32)


def build_features(processed_dir: Path, device: torch.device, cache_dir: Path):
    """Build exact 409-d U (Question) + 385-d V (Tag) centered features + 128-d SVD structural features."""
    q_df = pd.read_csv(processed_dir / "questions.csv")
    e_df = pd.read_csv(processed_dir / "question_tags.csv")

    q_ids = e_df["question_id"].astype(str).unique().tolist()
    tags = sorted(e_df["tag"].astype(str).unique().tolist())
    q_to_i = {q: i for i, q in enumerate(q_ids)}
    t_to_j = {t: j for j, t in enumerate(tags)}
    u_idx = e_df["question_id"].astype(str).map(q_to_i).to_numpy(dtype=np.int64)
    v_idx = e_df["tag"].astype(str).map(t_to_j).to_numpy(dtype=np.int64)
    n_u, n_v = len(q_ids), len(tags)

    M = csr_matrix((np.ones(len(u_idx), dtype=np.float32), (u_idx, v_idx)), shape=(n_u, n_v))
    M.sum_duplicates()
    M.data[:] = 1.0
    coo = M.tocoo()
    u_idx, v_idx = coo.row.astype(np.int64), coo.col.astype(np.int64)
    d_u = np.asarray(M.sum(axis=1)).ravel().astype(np.float32)
    d_v = np.asarray(M.sum(axis=0)).ravel().astype(np.float32)

    q_meta = q_df.drop_duplicates("question_id").copy()
    q_meta["qid_str"] = q_meta["question_id"].astype(str)
    q_meta = q_meta.set_index("qid_str").reindex(q_ids)
    titles = q_meta["title"].fillna("").astype(str).tolist()
    primary_tags = q_meta["primary_tag"].fillna("Unknown").astype(str).tolist()
    scores = np.log1p(np.maximum(0.0, q_meta["score"].fillna(0).to_numpy(dtype=np.float32)))
    views = np.log1p(np.maximum(0.0, q_meta["view_count"].fillna(0).to_numpy(dtype=np.float32)))
    log_du = np.log1p(d_u)
    log_dv = np.log1p(d_v)

    cache_dir.mkdir(parents=True, exist_ok=True)
    emb_cache = cache_dir / "so_minilm_embeddings.npz"
    if emb_cache.exists():
        z = np.load(emb_cache)
        if len(z["emb_u"]) == n_u and len(z["emb_v"]) == n_v:
            raw_u, raw_v = z["emb_u"], z["emb_v"]
        else:
            raw_u = raw_v = None
    else:
        raw_u = raw_v = None

    if raw_u is None:
        t0 = time.perf_counter()
        st_model = SentenceTransformer("all-MiniLM-L6-v2", device=str(device))
        raw_u = st_model.encode(titles, batch_size=256, show_progress_bar=False, normalize_embeddings=True).astype(np.float32)
        raw_v = st_model.encode(tags, batch_size=256, show_progress_bar=False, normalize_embeddings=True).astype(np.float32)
        np.savez_compressed(emb_cache, emb_u=raw_u, emb_v=raw_v)
        print(f"Encoded {n_u:,} titles + {n_v:,} tags with all-MiniLM-L6-v2 in {time.perf_counter() - t0:.2f}s", flush=True)

    # Center text embeddings (Section 2.2 of thesis)
    emb_u_c, mu_u = _center_and_norm(raw_u)
    emb_v_c, mu_v = _center_and_norm(raw_v)

    # 22-d one-hot primary_tag (top 20 + Unknown + Other)
    top20_pt = pd.Series(primary_tags).value_counts().head(20).index.tolist()
    pt_vocab = top20_pt + ["Unknown", "Other"]
    pt_to_col = {p: idx for idx, p in enumerate(top20_pt)}
    onehot = np.zeros((n_u, 22), dtype=np.float32)
    for i, pt in enumerate(primary_tags):
        if pt in pt_to_col:
            onehot[i, pt_to_col[pt]] = 1.0
        elif pt == "Unknown":
            onehot[i, 20] = 1.0
        else:
            onehot[i, 21] = 1.0

    num_u = StandardScaler().fit_transform(np.column_stack([scores, views, log_du])).astype(np.float32)
    num_v = StandardScaler().fit_transform(log_dv.reshape(-1, 1)).astype(np.float32)

    x_attr_u = np.hstack([emb_u_c, onehot, num_u]).astype(np.float32)  # 409-d
    x_attr_v = np.hstack([emb_v_c, num_v]).astype(np.float32)          # 385-d

    # Structural SVD(128) features on M and M^T
    svd_dim = min(128, min(n_u, n_v) - 1)
    svd_u = StandardScaler().fit_transform(TruncatedSVD(n_components=svd_dim, random_state=42).fit_transform(M)).astype(np.float32)
    svd_v = StandardScaler().fit_transform(TruncatedSVD(n_components=svd_dim, random_state=42).fit_transform(M.T)).astype(np.float32)

    # Build sparse normalized adjacency A_sym = D_U^(-1/2) A D_V^(-1/2) and binary A
    du_inv_sqrt = np.power(np.maximum(d_u, 1.0), -0.5)
    dv_inv_sqrt = np.power(np.maximum(d_v, 1.0), -0.5)
    sym_vals = (du_inv_sqrt[u_idx] * dv_inv_sqrt[v_idx]).astype(np.float32)

    idx_t = torch.tensor(np.vstack([u_idx, v_idx]), dtype=torch.long)
    idx_tt = torch.tensor(np.vstack([v_idx, u_idx]), dtype=torch.long)
    a_bin = torch.sparse_coo_tensor(idx_t, torch.ones(len(u_idx), dtype=torch.float32), size=(n_u, n_v)).coalesce()
    a_sym = torch.sparse_coo_tensor(idx_t, torch.tensor(sym_vals, dtype=torch.float32), size=(n_u, n_v)).coalesce()
    a_sym_t = torch.sparse_coo_tensor(idx_tt, torch.tensor(sym_vals, dtype=torch.float32), size=(n_v, n_u)).coalesce()

    return {
        "q_ids": q_ids, "tags": tags, "titles": titles, "q_meta": q_meta,
        "u_idx": u_idx, "v_idx": v_idx, "d_u": d_u, "d_v": d_v, "M": M,
        "x_attr_u": x_attr_u, "x_attr_v": x_attr_v, "svd_u": svd_u, "svd_v": svd_v,
        "mu_u": mu_u, "mu_v": mu_v, "pt_vocab": top20_pt,
        "a_bin": a_bin, "a_sym": a_sym, "a_sym_t": a_sym_t,
    }


def _loss_fn(c_u, c_v, a_bin, d_u_t, d_v_t, m_f, k, epoch, warmup_mi=40, alpha=1.0, beta=0.1):
    """Differentiable O(|E|·K) Barber Q_bip + normalized collapse reg + MI warm-up (Section 2.3)."""
    a_cv = torch.sparse.mm(a_bin, c_v)
    intra = (c_u * a_cv).sum() / m_f
    null = ((c_u.T @ d_u_t) / m_f * ((c_v.T @ d_v_t) / m_f)).sum()
    q_soft = intra - null
    l_bmod = -q_soft

    n_u, n_v = c_u.shape[0], c_v.shape[0]
    col_u = (math.sqrt(k) / n_u) * torch.norm(c_u.sum(dim=0), p=2) - 1.0
    col_v = (math.sqrt(k) / n_v) * torch.norm(c_v.sum(dim=0), p=2) - 1.0
    l_col_norm = 0.5 * (col_u + col_v) / (math.sqrt(k) - 1.0)

    if epoch >= warmup_mi and beta > 0:
        eps = 1e-12
        p_kl = (c_u.T @ a_cv) / m_f
        p_k = p_kl.sum(dim=1, keepdim=True)
        p_l = p_kl.sum(dim=0, keepdim=True)
        mi = (p_kl * torch.log((p_kl + eps) / (p_k * p_l + eps))).sum()
        l_mi = -mi
    else:
        l_mi = torch.tensor(0.0, device=c_u.device)

    return l_bmod + alpha * l_col_norm + beta * l_mi, float(q_soft.detach().cpu())


def train_variant(data, variant: str, k=16, epochs=200, seeds=(42, 43, 44, 45, 46), device=None):
    """Train either 'v2_full' (Gated Fusion + SVD + Centering) or 'v1_fair_center' (Attr-only + Centering)."""
    n_u, n_v = data["M"].shape
    m_f = float(len(data["u_idx"]))
    x_u = torch.tensor(data["x_attr_u"], device=device)
    x_v = torch.tensor(data["x_attr_v"], device=device)
    s_u = torch.tensor(data["svd_u"], device=device) if variant == "v2_full" else None
    s_v = torch.tensor(data["svd_v"], device=device) if variant == "v2_full" else None
    a_bin = data["a_bin"].to(device)
    a_sym = data["a_sym"].to(device)
    a_sym_t = data["a_sym_t"].to(device)
    d_u_t = torch.tensor(data["d_u"], device=device)
    d_v_t = torch.tensor(data["d_v"], device=device)

    warmup = 40 if variant == "v2_full" else 0
    q_list, ku_list, kv_list, sec_list, vram_list = [], [], [], [], []
    best_q = -1.0
    best_state = None
    best_pred_u = best_pred_v = best_cu = best_cv = None

    for seed in seeds:
        set_seed(seed)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        model = build_attr_bimodgnn_model(
            svd_dim=data["svd_u"].shape[1],
            attr_u_dim=x_u.shape[1],
            attr_v_dim=x_v.shape[1],
            k=k, hidden_dim=128, num_layers=2, dropout=0.3, tau=1.0,
            svd_drop_prob=0.2 if variant == "v2_full" else 0.0,
        ).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)

        model.train()
        for ep in range(epochs):
            opt.zero_grad()
            c_u, c_v, _ = model(x_u, x_v, a_sym, a_sym_t, s_u, s_v)
            loss, _ = _loss_fn(c_u, c_v, a_bin, d_u_t, d_v_t, m_f, k, ep, warmup_mi=warmup)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            c_u, c_v, _ = model(x_u, x_v, a_sym, a_sym_t, s_u, s_v)
            pred_u = c_u.argmax(dim=1).cpu().numpy()
            pred_v = c_v.argmax(dim=1).cpu().numpy()
            cu_np = c_u.cpu().numpy()
            cv_np = c_v.cpu().numpy()

        q_hard = compute_q_bip_hard(data["u_idx"], data["v_idx"], pred_u, pred_v, n_u, n_v)
        elapsed = time.perf_counter() - t0
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
        q_list.append(q_hard)
        ku_list.append(int(len(np.unique(pred_u))))
        kv_list.append(int(len(np.unique(pred_v))))
        sec_list.append(elapsed)
        vram_list.append(peak_mb)
        print(f"  [{variant}] seed={seed} | Q_bip={q_hard:.4f} | k_u={ku_list[-1]}/{k} | {elapsed:.2f}s | VRAM={peak_mb:.1f} MB", flush=True)

        if q_hard > best_q:
            best_q = q_hard
            best_state = {k_p: v_p.detach().cpu() for k_p, v_p in model.state_dict().items()}
            best_pred_u, best_pred_v = pred_u, pred_v
            best_cu, best_cv = cu_np, cv_np

    return {
        "q_mean": float(np.mean(q_list)),
        "q_std": float(np.std(q_list, ddof=1)) if len(q_list) > 1 else 0.0,
        "q_best": float(best_q),
        "ku_mean": float(np.mean(ku_list)),
        "kv_mean": float(np.mean(kv_list)),
        "sec_mean": float(np.mean(sec_list)),
        "vram_mb": float(np.max(vram_list)),
        "best_state": best_state,
        "best_pred_u": best_pred_u,
        "best_pred_v": best_pred_v,
        "best_cu": best_cu,
        "best_cv": best_cv,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--analysis", default="data/analysis")
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    p_dir, a_dir = Path(args.processed), Path(args.analysis)
    out_dir = a_dir / "attr_bimodgnn"
    out_dir.mkdir(parents=True, exist_ok=True)

    data = build_features(p_dir, device, out_dir)
    res_v2 = train_variant(data, "v2_full", k=args.k, epochs=args.epochs, seeds=args.seeds, device=device)
    res_v1c = train_variant(data, "v1_fair_center", k=args.k, epochs=args.epochs, seeds=args.seeds, device=device)

    # Compute row-normalized 16x16 co-cluster block matrix C_U^T A C_V (Figure 9 in thesis)
    M = data["M"]
    block = (res_v2["best_cu"].T @ (M @ res_v2["best_cv"])).astype(np.float64)
    row_sums = block.sum(axis=1, keepdims=True)
    block_norm = np.divide(block, row_sums, out=np.zeros_like(block), where=row_sums > 0)
    pd.DataFrame(
        np.round(block_norm, 4),
        index=[f"Q-C{i+1}" for i in range(args.k)],
        columns=[f"T-C{j+1}" for j in range(args.k)],
    ).to_csv(out_dir / "so_block_matrix.csv")

    # Co-cluster summary table for Attr-BiModGNN-v2 (best seed)
    pred_u, pred_v = res_v2["best_pred_u"], res_v2["best_pred_v"]
    d_v = data["d_v"]
    scores_raw = data["q_meta"]["score"].fillna(0).to_numpy(dtype=np.int64)
    rows = []
    for cid in range(args.k):
        q_idx = np.where(pred_u == cid)[0]
        t_idx = np.where(pred_v == cid)[0]
        if len(q_idx) == 0 and len(t_idx) == 0:
            continue
        top_t = [data["tags"][j] for j in sorted(t_idx, key=lambda j: -d_v[j])[:8]]
        top_q = [data["titles"][i][:85] for i in sorted(q_idx, key=lambda i: -scores_raw[i])[:2]]
        rows.append({
            "Cluster": cid + 1,
            "Questions": int(len(q_idx)),
            "Tags": int(len(t_idx)),
            "Top Tags": ", ".join(top_t),
            "Top Questions": " | ".join(top_q),
        })
    pd.DataFrame(rows).sort_values("Questions", ascending=False).to_csv(out_dir / "so_co_clusters_summary.csv", index=False)

    # Merge comparison table with existing bipartite_cocluster_comparison.csv
    cmp_rows = [
        {
            "method": "Attr-BiModGNN-v2 (Full, 5 seeds)",
            "q_bip_barber": round(res_v2["q_mean"], 5),
            "q_bip_std": round(res_v2["q_std"], 5),
            "active_clusters_q": round(res_v2["ku_mean"], 1),
            "active_clusters_t": round(res_v2["kv_mean"], 1),
            "seconds": round(res_v2["sec_mean"], 2),
            "uses_text": "Có (MiniLM)",
            "cold_start": "Có",
        },
        {
            "method": "V1_fair + Centering (Tối giản, 5 seeds)",
            "q_bip_barber": round(res_v1c["q_mean"], 5),
            "q_bip_std": round(res_v1c["q_std"], 5),
            "active_clusters_q": round(res_v1c["ku_mean"], 1),
            "active_clusters_t": round(res_v1c["kv_mean"], 1),
            "seconds": round(res_v1c["sec_mean"], 2),
            "uses_text": "Có (MiniLM)",
            "cold_start": "Có",
        },
    ]
    bip_cmp = a_dir / "bipartite_cocluster_comparison.csv"
    if bip_cmp.exists():
        old_df = pd.read_csv(bip_cmp)
        for r in old_df.itertuples(index=False):
            cmp_rows.append({
                "method": str(r.method),
                "q_bip_barber": float(r.q_bip_barber),
                "q_bip_std": 0.0,
                "active_clusters_q": float(r.active_clusters_q),
                "active_clusters_t": float(r.active_clusters_t),
                "seconds": float(r.seconds),
                "uses_text": "Không",
                "cold_start": "Không",
            })
    pd.DataFrame(cmp_rows).sort_values("q_bip_barber", ascending=False).to_csv(out_dir / "so_baseline_comparison.csv", index=False)

    # Save checkpoint + metadata for true neural Cold-Start inference
    torch.save({
        "model_state_dict": res_v2["best_state"],
        "svd_dim": int(data["svd_u"].shape[1]),
        "attr_u_dim": int(data["x_attr_u"].shape[1]),
        "attr_v_dim": int(data["x_attr_v"].shape[1]),
        "k": int(args.k),
        "mu_u": data["mu_u"],
        "pt_vocab": data["pt_vocab"],
    }, out_dir / "so_attr_bimodgnn_final.pt")

    summary = {
        "dataset_source": "stackoverflow_api",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "k": int(args.k),
        "epochs": int(args.epochs),
        "seeds": list(args.seeds),
        "num_u": int(M.shape[0]),
        "num_v": int(M.shape[1]),
        "num_edges": int(M.nnz),
        "q_bip_v2_mean": round(res_v2["q_mean"], 5),
        "q_bip_v2_std": round(res_v2["q_std"], 5),
        "q_bip_v2_best": round(res_v2["q_best"], 5),
        "active_clusters_u": int(len(np.unique(pred_u))),
        "active_clusters_v": int(len(np.unique(pred_v))),
        "peak_vram_mb": round(res_v2["vram_mb"], 1),
        "sec_per_seed_v2": round(res_v2["sec_mean"], 2),
        "q_bip_v1_fair_center_mean": round(res_v1c["q_mean"], 5),
        "q_bip_v1_fair_center_std": round(res_v1c["q_std"], 5),
        "sec_per_seed_v1_fair_center": round(res_v1c["sec_mean"], 2),
    }
    (out_dir / "so_attr_bimodgnn_results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nFINAL SUMMARY:\n" + json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
