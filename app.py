"""Streamlit dashboard for Repo–Topic SNA."""
import json
import hashlib
import os
import sqlite3
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit.components.v1 import declare_component

from src.repo_graph import ALGORITHMS, DEFAULT_LIMIT, MAX_LIMIT, MAX_ORIGINS, RepositoryGraphService
from src.prepare import EXCLUDED_TAG, MIN_SCORE, MIN_VIEWS
from src.repo_ranking import METHODS, rank_repositories
from src.repo_health import inspect_repository
from src.influence import run_topic_influence
from src.attr_bimodgnn import (
    evaluate_projection_q_bip,
    load_attr_bimodgnn_bundle,
    predict_cold_start_preview,
)
from src.bipartite_sna import recommend_tags_live

st.set_page_config(page_title="Stack Overflow Question–Tag SNA Explorer", page_icon="🕸️", layout="wide",
                   initial_sidebar_state="auto")
ROOT = Path(__file__).resolve().parent
DB_PATH = Path(os.environ.get("SNA_DB_PATH", str(ROOT / "data" / "stackoverflow.db")))
repository_network = declare_component("repository_network", path=str(ROOT / "src" / "repo_network"))
ALGORITHM_NAMES = {"louvain": "Louvain", "leiden": "Leiden", "girvan_newman": "Girvan–Newman"}


def ui_vocab(source):
    if source == "huggingface_api":
        return {
            "entity": "model", "Entity": "Model", "Entities": "Models",
            "tag": "tag", "Tag": "Tag", "Tags": "Tags",
            "likes": "Likes", "likes_l": "likes", "downloads": "Downloads", "downloads_l": "downloads",
            "category": "Pipeline / Library", "category_l": "pipeline / library",
            "platform": "Hugging Face",
            "quality_note": "chất lượng mô hình (benchmark)",
            "file_prefix": "model",
        }
    if source == "github_api":
        return {
            "entity": "repository", "Entity": "Repository", "Entities": "Repositories",
            "tag": "topic", "Tag": "Topic", "Tags": "Topics",
            "likes": "Stars", "likes_l": "stars", "downloads": "Forks", "downloads_l": "forks",
            "category": "Ngôn ngữ", "category_l": "ngôn ngữ",
            "platform": "GitHub",
            "quality_note": "chất lượng mã nguồn",
            "file_prefix": "repo",
        }
    return {
        "entity": "câu hỏi", "Entity": "Câu hỏi", "Entities": "Câu hỏi",
        "tag": "tag", "Tag": "Tag", "Tags": "Tags",
        "likes": "Score", "likes_l": "score", "downloads": "Lượt xem", "downloads_l": "lượt xem",
        "category": "Tag chính", "category_l": "tag chính",
        "platform": "Stack Overflow",
        "quality_note": "chất lượng câu trả lời",
        "file_prefix": "question",
    }


@st.cache_resource
def load_repository_index(path, version):
    return RepositoryGraphService(path)


@st.cache_data(max_entries=64)
def load_repo_explorer_graph(path, version, origin_id, query, topic, algorithm, limit, languages, years,
                             similarity="idf_cosine", backbone="mst_knn", expand_mode="ppr"):
    svc = load_repository_index(path, version)
    if origin_id:
        return svc.graph(origin_id, algorithm, limit, languages=languages, years=years,
                         similarity=similarity, backbone=backbone, expand_mode=expand_mode)
    return svc.graph_by_query(
        query, algorithm, limit, topic=topic, languages=languages, years=years,
        similarity=similarity, backbone=backbone, expand_mode=expand_mode,
    )


def show_repository_explorer():
    try:
        # A crawl may update the WAL before checkpointing changes into the main file.
        files = [DB_PATH, DB_PATH.with_name(DB_PATH.name + "-wal")]
        version = (
            EXCLUDED_TAG, MIN_SCORE, MIN_VIEWS,
            *((p.stat().st_mtime_ns, p.stat().st_size) if p.exists() else (0, 0) for p in files),
        )
        index = load_repository_index(str(DB_PATH), version)
    except (OSError, sqlite3.Error, ValueError) as error:
        st.error(f"Không đọc được {DB_PATH.name}: {error}")
        return
    if not index.repositories:
        st.info("Không có câu hỏi đạt điều kiện lọc.")
        return
    v = ui_vocab(index.source)
    source_label = {
        "stackoverflow_api": "Stack Exchange v2.3",
        "huggingface_api": "Hugging Face API",
        "github_api": "GitHub API",
    }.get(index.source, str(index.source))
    k1, k2, k3 = st.columns(3)
    k1.metric(f"{v['Entities']} hợp lệ", f"{len(index.repositories):,}")
    k2.metric(f"{v['Tags']} duy nhất", f"{index.topic_count:,}")
    k3.metric("Nguồn dữ liệu", source_label)
    st.caption(
        f"Phép chiếu đối ngẫu {v['Entity']}–{v['Entity']} (từ mạng hai phía {v['Entity']}–{v['Tag']}): "
        f"**Nút = {v['Entity']}**, **Cạnh = tập {v['Tag']} gắn chung** "
        f"(rê chuột lên cạnh để xem các {v['tag']} chung; bấm nút để xem chi tiết & đổi tâm)."
    )

    default_topic = index.topics_by_count[0][0] if index.topics_by_count else ""
    if "explorer_topic" not in st.session_state and "explorer_query" not in st.session_state and "explorer_origin" not in st.session_state:
        linked_origin = (st.query_params.get("origin") or "").strip()
        linked_topic = (st.query_params.get("topic") or "").strip().casefold()
        if linked_origin in index.repositories:
            st.session_state.explorer_origin = linked_origin
            st.session_state.explorer_topic = ""
            st.session_state.explorer_query = ""
        else:
            st.session_state.explorer_origin = ""
            st.session_state.explorer_topic = linked_topic if linked_topic in index.topic_index else default_topic
            st.session_state.explorer_query = ""

    search_col, topic_col = st.columns([6, 6], vertical_alignment="top")
    with search_col.form("explorer_keyword_form", border=False):
        q_col, btn_col = st.columns([5, 2], vertical_alignment="bottom")
        query_input = q_col.text_input(
            f"Tìm theo {v['entity']}, {v['tag']} hoặc từ khóa",
            value=st.session_state.get("explorer_query", ""),
            placeholder="Ví dụ: python, c#, node.js, reactjs, docker..." if index.source != "huggingface_api"
            else "Ví dụ: gguf, reasoning, lora, diffusers...",
            max_chars=250,
            key="explorer_query_input",
        )
        submitted_query = btn_col.form_submit_button("Khám phá", type="primary", use_container_width=True)
    if submitted_query and query_input.strip():
        st.session_state.explorer_query = query_input.strip()
        st.session_state.explorer_topic = ""
        st.session_state.explorer_origin = ""

    topic_matches = index.search_topics(query_input, limit=30)
    if topic_matches:
        topic_names = [t for t, _ in topic_matches]
        topic_counts = dict(topic_matches)
        current_topic = st.session_state.get("explorer_topic", "")
        default_idx = topic_names.index(current_topic) if current_topic in topic_names else 0
        with topic_col.form("explorer_topic_form", border=False):
            t_col, t_btn = st.columns([5, 2], vertical_alignment="bottom")
            picked_topic = t_col.selectbox(
                f"{v['Tag']} khớp từ khóa" if query_input.strip() else f"Chọn nhanh {v['tag']} phổ biến",
                topic_names,
                index=default_idx,
                format_func=lambda t: f"{t} ({topic_counts[t]:,} {v['entity']})",
            )
            submitted_topic = t_btn.form_submit_button(f"Mở {v['tag']}", use_container_width=True)
        if submitted_topic:
            st.session_state.explorer_topic = picked_topic
            st.session_state.explorer_query = ""
            st.session_state.explorer_origin = ""

    active_origin = st.session_state.get("explorer_origin", "")
    active_topic = st.session_state.get("explorer_topic", "")
    active_query = st.session_state.get("explorer_query", "")
    if not active_origin and not active_topic and not active_query:
        active_topic = default_topic
        st.session_state.explorer_topic = active_topic

    # 1-click popular tag chips for effortless exploration
    quick_tags = [t for t, _ in index.topics_by_count[:6]]
    if quick_tags:
        chip_cols = st.columns([1.3, *[1] * len(quick_tags)], vertical_alignment="center")
        chip_cols[0].caption(f"{v['Tag']} nổi bật:")
        for col, tag_name in zip(chip_cols[1:], quick_tags):
            is_cur = (active_topic == tag_name and not active_origin and not active_query)
            if col.button(
                f"#{tag_name}", key=f"quick_tag_{tag_name}",
                type="primary" if is_cur else "secondary",
                use_container_width=True,
            ):
                st.session_state.explorer_topic = tag_name
                st.session_state.explorer_query = ""
                st.session_state.explorer_origin = ""
                st.rerun()
    if active_origin:
        b1, b2 = st.columns([5, 2], vertical_alignment="center")
        b1.caption(f"Đang xem mạng lân cận xoay quanh 1 {v['entity']} tâm cụ thể.")
        if b2.button(f"← Quay về #{default_topic}", key="reset_to_default_tag", use_container_width=True):
            st.session_state.explorer_origin = ""
            st.session_state.explorer_query = ""
            st.session_state.explorer_topic = default_topic
            st.rerun()

    with st.expander("Thiết lập đồ thị"):
        s_col1, s_col2, s_col3 = st.columns(3)
        similarity = s_col1.selectbox(
            "Độ tương đồng cạnh",
            ["idf_cosine", "jaccard"],
            format_func={"idf_cosine": "IDF / Adamic–Adar Cosine", "jaccard": "Jaccard thuần"}.get,
            key="repo_similarity",
        )
        backbone = s_col2.selectbox(
            "Lọc xương sống đồ thị",
            ["mst_knn", "knn"],
            format_func={"mst_knn": "MST (Kruskal) + k-NN top 5", "knn": "Chỉ k-NN top 5"}.get,
            key="repo_backbone",
        )
        expand_mode = s_col3.selectbox(
            "Mở rộng lân cận khi đổi tâm",
            ["ppr", "direct"],
            format_func={"ppr": "Personalized PageRank (đa bước)", "direct": "Trực tiếp 1 bước"}.get,
            key="repo_expand_mode",
        )
        limit = st.select_slider(f"Số nút {v['entity']} tối đa", [10, 20, 35, 50, MAX_LIMIT], value=35, key="repo_limit")
        languages = st.multiselect(f"Lọc {v['entity']} theo {v['category_l']}", sorted({repo.language for repo in index.repositories.values()}), key="repo_languages")
        year_options = sorted({repo.created.year for repo in index.repositories.values() if repo.created})
        years = None
        if year_options and st.checkbox(f"Lọc {v['entity']} theo năm tạo", key="repo_year_filter"):
            if len(year_options) == 1:
                years = (year_options[0], year_options[0])
                st.caption(f"Năm tạo: {year_options[0]}")
            else:
                years = st.select_slider("Khoảng năm tạo", year_options, value=(year_options[0], year_options[-1]), key="repo_year_range")
        st.caption(f"Nút là các {v['entity']} liên quan (viền cam nét đứt = cầu nối Betweenness); cạnh nối các {v['entity']} dùng chung {v['tag']}.")

    try:
        with st.spinner(f"Đang dựng đồ thị {v['entity']} theo {v['tag']} chung…"):
            graph = load_repo_explorer_graph(
                str(DB_PATH), version, active_origin, active_query, active_topic,
                "louvain", limit, tuple(sorted(languages)), years,
                similarity=similarity, backbone=backbone, expand_mode=expand_mode,
            )
    except (RuntimeError, ValueError) as error:
        st.warning(str(error))
        return

    raw_label = graph.get("query_label") or ""
    if raw_label.startswith("Topic: "):
        raw_label = "Tag: " + raw_label[len("Topic: "):]
    st.subheader(raw_label or (f"{v['Tag']}: {active_topic}" if active_topic else f"Tìm kiếm: {active_query}"))
    st.session_state.explorer_resolved_topic = active_topic or ""
    origins = tuple(graph["origins"])
    metrics = graph["metrics"]
    st.caption(
        f"{metrics['nodes']} nút ({v['entity']}) · {metrics['edges']} cạnh (tập {v['tag']} chung) · "
        f"{metrics['communities']} cộng đồng · Modularity {metrics['modularity']:.4f} · "
        f"{metrics.get('bridges', 0)} {v['entity']} cầu nối (Betweenness)"
    )
    nodes = {node["id"]: node for node in graph["nodes"]}
    chart_key = "repo_network_selection"
    network = {
        "graph_mode": "repo_nodes",
        "source": index.source,
        "similarity_mode": graph.get("similarity_mode", similarity),
        "origins": graph["origins"], "nodes": graph["nodes"], "edges": graph["edges"],
    }
    revision = hashlib.sha256(json.dumps(network, sort_keys=True).encode()).hexdigest()

    def recenter():
        event = st.session_state.get(chart_key)
        if isinstance(event, dict) and event.get("revision") == revision and event.get("id") in nodes:
            st.session_state.explorer_origin = event["id"]
            st.session_state.explorer_topic = ""
            st.session_state.explorer_query = ""

    repository_network(graph=network, revision=revision, key=chart_key, default=None, on_change=recenter)
    st.caption(f"Kéo nút hoặc nền để sắp xếp. Rê chuột lên cạnh để xem các {v['tag']} chung; bấm nút để xem thông tin, đường tương đồng ngắn nhất, hoặc dựng lại đồ thị từ {v['entity']} đó.")
    gexf = nx.Graph()
    for rid, node in nodes.items():
        gexf.add_node(rid, label=node["name"], community=node["community"], stars=node["stars"],
                      language=node["language"], origin=rid in origins)
    for edge in graph["edges"]:
        gexf.add_edge(edge["source"], edge["target"], weight=edge["weight"],
                      shared_topics=", ".join(edge.get("shared_topics", [])))
    file_slug = (raw_label or active_topic or active_query or active_origin).replace("/", "_").replace(" ", "_").replace(":", "")[:40]
    st.download_button(
        f"Tải mạng {v['entity']}–{v['entity']} cho Gephi (GEXF)",
        "\n".join(nx.generate_gexf(gexf)).encode("utf-8"), file_name=f"{v['file_prefix']}-explorer-{file_slug}.gexf", key="download_explorer_gexf",
    )
    with st.expander("Nguồn dữ liệu và cách đọc đồ thị"):
        st.write(f"{index.raw_count:,} {v['entity']} gốc · {index.link_count:,} liên kết {v['entity']}–{v['tag']}.")
        st.write(f"Giữ {v['entity']} có ít nhất {MIN_SCORE:,} {v['likes_l']} và {MIN_VIEWS:,} {v['downloads_l']}. Giữ đầy đủ tag công nghệ (kể cả `python`, `c#`, `c++`, `.net`, `node.js`).")
        st.write(f"Nút là {v['entity']} (kích thước theo {v['likes_l']}); cạnh nối các {v['entity']} gắn chung {v['tag']} (trọng số IDF-Cosine hoặc Jaccard). Toàn bộ phần Phân tích topic dùng phép chiếu đối ngẫu: Nút = {v['Tag']}, Cạnh = tập {v['Entity']} chung.")


@st.cache_data

def load_data(path):
    base = Path(path)
    processed = base / "processed"
    analysis = base / "analysis"
    repos = pd.read_csv(processed / "questions.csv")
    edges = pd.read_csv(processed / "question_tags.csv", keep_default_na=False)
    ranking = pd.read_csv(analysis / "topic_centrality.csv")
    hubs = pd.read_csv(analysis / "question_hubs.csv")
    repo_communities = pd.read_csv(analysis / "question_communities.csv")
    summary = json.loads((analysis / "summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((processed / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("cleaning") != summary.get("cleaning"):
        raise ValueError("Kết quả phân tích chưa dùng cùng bộ lọc. Hãy chạy lại src.analyze.")
    return repos, edges, ranking, hubs, repo_communities, summary, manifest


@st.cache_resource

def load_graph(path):
    return nx.read_gexf(str(Path(path) / "analysis" / "topic_network.gexf"))


@st.cache_data
def load_partition(path, algorithm):
    analysis = Path(path) / 'analysis'
    return (pd.read_csv(analysis / f'topic_communities_{algorithm}.csv'),
            pd.read_csv(analysis / f'question_communities_{algorithm}.csv'))


@st.cache_data
def load_influence(path):
    analysis = Path(path) / "analysis"
    curves_file = analysis / "influence_curves.csv"
    seeds_file = analysis / "influence_seeds.csv"
    cov_file = analysis / "question_coverage.csv"
    if not (curves_file.exists() and seeds_file.exists()):
        return None
    curves = pd.read_csv(curves_file)
    seeds = pd.read_csv(seeds_file)
    repo_cov = pd.read_csv(cov_file) if cov_file.exists() else pd.DataFrame()
    return curves, seeds, repo_cov


@st.cache_data
def load_attr_bimodgnn(path, source=None):
    return load_attr_bimodgnn_bundle(Path(path) / "analysis", expected_source=source)


@st.cache_data
def load_temporal_link(path):
    analysis = Path(path) / "analysis"
    files = {
        "lp_eval": analysis / "link_prediction_eval.csv",
        "lp_top": analysis / "link_prediction_top.csv",
        "temp_summary": analysis / "temporal_summary.csv",
        "temp_topics": analysis / "temporal_topics.csv",
    }
    if not any(f.exists() for f in files.values()):
        return None
    out = {}
    for key, fpath in files.items():
        if fpath.exists() and fpath.stat().st_size > 2:
            try:
                out[key] = pd.read_csv(fpath)
            except pd.errors.EmptyDataError:
                out[key] = pd.DataFrame()
        else:
            out[key] = pd.DataFrame()
    return out


@st.cache_data(max_entries=16)
def run_live_topic_influence(path, prob_mode, scale, k, mc):
    G_live = load_graph(path)
    ranking_live = pd.read_csv(Path(path) / "analysis" / "topic_centrality.csv")
    return run_topic_influence(G_live, ranking_live, k=k, mc=mc, seed=42, prob_mode=prob_mode, scale=scale)


COMMUNITY_NAME_RULES = (
    ({"reactjs", "javascript", "typescript", "node.js", "next.js", "angular"}, "Frontend Web & JS/TS"),
    ({"python", "python-3.x", "pandas", "fastapi", "django", "pip"}, "Python, Web API & Data"),
    ({"c++", "c", "c++20", "c++17", "language-lawyer"}, "C / C++ & Hệ thống"),
    ({"ios", "swift", "swiftui", "xcode", "react-native"}, "Apple / iOS, Swift & React Native"),
    ({"android", "java", "kotlin", "spring-boot", "android-jetpack-compose"}, "Android, Java, Kotlin & Spring"),
    ({"c#", ".net", "asp.net-core", "blazor", ".net-core"}, "C# & .NET Ecosystem"),
    ({"vs-code", "github", "git", "github-actions", "azure", "gitlab"}, "Git, CI/CD, Azure & IDE"),
    ({"docker", "kubernetes", "docker-compose", "linux", "ubuntu"}, "Docker, Kubernetes & Linux"),
    ({"postgresql", "mysql", "sql", "sql-server", "prisma", "nestjs"}, "Cơ sở dữ liệu & Backend Auth"),
    ({"pytorch", "tensorflow", "machine-learning", "openai-api", "langchain"}, "AI / ML & LLM Engineering"),
    ({"vue.js", "vite", "php", "laravel", "svelte", "vuejs3"}, "Vue, Vite & PHP/Laravel"),
    ({"flutter", "dart", "firebase", "google-cloud-platform"}, "Flutter, Dart & Firebase/GCP"),
    ({"google-chrome", "selenium-webdriver", "playwright", "cypress"}, "Trình duyệt & Tự động hóa"),
    ({"amazon-web-services", "terraform", "aws-lambda", "amazon-s3"}, "AWS & Hạ tầng Cloud"),
    ({"redux", "react-redux", "redux-toolkit"}, "Redux & Quản lý trạng thái"),
    ({"go", "generics"}, "Go (Golang)"),
    ({"rust", "rust-cargo"}, "Rust & Cargo"),
)


def build_community_names(ranking_df):
    """Map each community ID to a readable ecosystem name from its dominant tags."""
    names = {0: "Chưa phân loại"}
    if ranking_df is None or ranking_df.empty:
        return names
    used = set()
    for cid, grp in ranking_df.groupby("community"):
        cid_int = int(cid)
        ordered = grp.sort_values("question_count", ascending=False)["topic"].astype(str).tolist()
        top_set = set(ordered[:8])
        label = ""
        best_hits = 0
        for keywords, title in COMMUNITY_NAME_RULES:
            hits = len(top_set & keywords)
            if hits > best_hits:
                best_hits = hits
                label = title
        if not label or label in used:
            label = " / ".join(ordered[:2]) if ordered else f"Nhóm {cid_int}"
        used.add(label)
        names[cid_int] = label
    return names


@st.cache_data
def load_full_bipartite_layout(path):
    p = Path(path)
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


@st.cache_data
def load_bipartite_bundle(base):
    a_dir = Path(base) / "analysis"
    s_path = a_dir / "bipartite_summary.json"
    if not s_path.exists():
        return None
    read_opt = lambda name: pd.read_csv(a_dir / name) if (a_dir / name).exists() else pd.DataFrame()
    return {
        "summary": json.loads(s_path.read_text(encoding="utf-8")),
        "tag_metrics": read_opt("bipartite_tag_metrics.csv"),
        "cocluster_cmp": read_opt("bipartite_cocluster_comparison.csv"),
        "coclusters": read_opt("bipartite_coclusters.csv"),
        "lp_eval": read_opt("bipartite_lp_eval.csv"),
        "lp_examples": read_opt("bipartite_lp_examples.csv"),
    }


@st.cache_data
def load_full_bipartite_edges(edges_path, layout_path):
    df = load_full_bipartite_layout(layout_path)
    ep = Path(edges_path)
    if df.empty or not ep.exists():
        return [], []
    coord = dict(zip(df["node_id"].astype(str), zip(df["x"], df["y"])))
    e_df = pd.read_csv(ep, usecols=["question_id", "tag"])
    ex, ey = [], []
    for qid, tag in zip(e_df["question_id"].astype(str), e_df["tag"].astype(str)):
        tid = f"tag:{tag}"
        if qid in coord and tid in coord:
            ex.extend([coord[qid][0], coord[tid][0], None])
            ey.extend([coord[qid][1], coord[tid][1], None])
    return ex, ey


def graph_chart(G, ranking, max_nodes=90, highlight_seeds=None, predicted_edges=None, entity_label="Models"):
    if not G:
        return go.Figure()
    seed_set = set(highlight_seeds or ())
    pred_list = list(predicted_edges or ())
    comm_names = build_community_names(ranking)
    pred_nodes = [n for u, v, _ in pred_list for n in (u, v)]
    leaders = ranking.nlargest(max_nodes, "degree_centrality").topic.tolist()
    chosen = list(dict.fromkeys([v for v in leaders if v in G] + [v for v in seed_set if v in G] + [v for v in pred_nodes if v in G]))
    H = G.subgraph(chosen).copy()
    pos = nx.spring_layout(H, seed=42, weight="weight", iterations=70)
    lines_x, lines_y = [], []
    for a, b in H.edges():
        lines_x.extend([pos[a][0], pos[b][0], None])
        lines_y.extend([pos[a][1], pos[b][1], None])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=lines_x, y=lines_y, mode="lines", line={"width": 0.5, "color": "#a4aebb"}, hoverinfo="skip", name="Cạnh hiện có"))
    if pred_list:
        px_x, px_y, mid_x, mid_y, mid_hover = [], [], [], [], []
        for u, v, label in pred_list:
            if u in pos and v in pos:
                px_x.extend([pos[u][0], pos[v][0], None])
                px_y.extend([pos[u][1], pos[v][1], None])
                mid_x.append((pos[u][0] + pos[v][0]) / 2.0)
                mid_y.append((pos[u][1] + pos[v][1]) / 2.0)
                mid_hover.append(f"<b>Dự đoán: {u} ↔ {v}</b><br>{label}")
        if px_x:
            fig.add_trace(go.Scatter(
                x=px_x, y=px_y, mode="lines",
                line={"width": 2.4, "color": "#e11d48", "dash": "dash"},
                hoverinfo="skip", name="Liên kết dự đoán",
            ))
            fig.add_trace(go.Scatter(
                x=mid_x, y=mid_y, mode="markers", text=mid_hover, hovertemplate="%{text}<extra></extra>",
                marker={"size": 8, "color": "#e11d48", "opacity": 0.01},
                showlegend=False,
            ))
    x, y, hover, sizes, groups = [], [], [], [], []
    sx, sy, shover, slabels = [], [], [], []
    attrs = ranking.set_index("topic")
    pred_node_set = set(pred_nodes)
    for node in H:
        item = attrs.loc[node]
        cid_i = int(item.community)
        tip = f"{node}<br>{entity_label}: {int(item.question_count):,}<br>Degree: {int(item.degree)}<br>Cộng đồng: C{cid_i} — {comm_names.get(cid_i, cid_i)}"
        if node in seed_set:
            sx.append(pos[node][0])
            sy.append(pos[node][1])
            shover.append(f"<b>SEED: {node}</b><br>" + tip)
            slabels.append(node)
        else:
            x.append(pos[node][0])
            y.append(pos[node][1])
            hover.append(tip)
            sizes.append(9 + min(29, 3.6 * np.log1p(item.question_count)))
            groups.append(int(item.community))
    fig.add_trace(go.Scatter(x=x, y=y, mode="markers", text=hover, hovertemplate="%{text}<extra></extra>",
                             marker={"size": sizes, "color": groups, "colorscale": "Turbo",
                                     "line": {"color": "#ffffff", "width": 0.6},
                                     "opacity": 0.72 if (seed_set or pred_node_set) else 0.89},
                             name="Tag"))
    if sx:
        fig.add_trace(go.Scatter(
            x=sx, y=sy, mode="markers+text", text=slabels, textposition="top center",
            hovertext=shover, hovertemplate="%{hovertext}<extra></extra>",
            marker={"size": 22, "color": "#e11d48", "symbol": "star",
                    "line": {"color": "#111827", "width": 1.2}},
            textfont={"size": 11, "color": "#111827"},
            name="Hạt giống",
        ))
    show_leg = bool(sx or pred_list)
    fig.update_layout(
        height=640,
        showlegend=show_leg,
        legend=dict(orientation="h", yanchor="top", y=-0.02, xanchor="center", x=0.5),
        margin=dict(l=0, r=0, t=0, b=36 if show_leg else 0),
        xaxis=dict(visible=False), yaxis=dict(visible=False),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def recommend(question_title, questions, edges, limit=15):
    ids = questions.loc[questions.title == question_title, "question_id"]
    if ids.empty:
        return pd.DataFrame()
    qid = ids.iloc[0]
    focus = set(edges.loc[edges.question_id == qid, "tag"])
    if not focus:
        return pd.DataFrame()
    candidate_ids = set(edges.loc[edges.tag.isin(focus), "question_id"])
    candidate_ids.discard(qid)
    subset = edges[edges.question_id.isin(candidate_ids)]
    tag_sets = subset.groupby("question_id").tag.agg(set)
    scores = []
    for cid, tags in tag_sets.items():
        shared = focus & tags
        sim = len(shared) / len(focus | tags)
        if sim:
            scores.append((cid, sim, ", ".join(sorted(shared))))
    if not scores:
        return pd.DataFrame()
    results = pd.DataFrame(scores, columns=["question_id", "jaccard", "shared_tags"])
    results = results.merge(questions[["question_id", "title", "score", "url"]], on="question_id", how="left")
    return results.sort_values(["jaccard", "score"], ascending=[False, False]).head(limit)


@st.cache_data(max_entries=16, show_spinner="Đang tính điểm xếp hạng…")
def load_repository_ranking(repos, edges, hubs, focus, members):
    return rank_repositories(repos, edges, hubs, focus, members)


@st.cache_data(ttl=1800, max_entries=64, show_spinner=False)
def load_repository_health(full_name):
    return inspect_repository(full_name)


def show_repository_health(display):
    with st.expander("So sánh bảo trì, tài liệu và CI"):
        st.caption("Chọn tối đa 3 repo trong bảng. GitHub chỉ được gọi khi bạn bấm kiểm tra.")
        selected = st.multiselect("Repository cần kiểm tra", display.full_name.tolist(), max_selections=3)
        if st.button("Kiểm tra trên GitHub", disabled=not selected):
            with st.spinner("Đang lấy thông tin công khai từ GitHub…"):
                st.session_state.repo_health_results = [load_repository_health(name) for name in selected]
        results = st.session_state.get("repo_health_results", [])
        if not selected or [row["repository"] for row in results] != selected:
            return
        rows = []
        for signal in results:
            count = signal.get("workflow_count")
            ci = f"{signal['workflow_successes']}/{count} thành công" if count else (
                "Không thấy lượt chạy phù hợp" if count == 0 else "Chưa có dữ liệu"
            )
            files = signal.get("files", {})
            archived = signal.get("archived")
            health = signal.get("health_percentage")
            rows.append({
                "Repository": signal["repository"],
                "Push gần nhất": signal.get("pushed_at") or "Chưa có dữ liệu",
                "Đã lưu trữ": {True: "Có", False: "Không"}.get(archived, "Chưa có dữ liệu"),
                "Hồ sơ cộng đồng": f"{health}%" if health is not None else "Chưa có dữ liệu",
                "README": {True: "Có", False: "Không"}.get(files.get("readme"), "Chưa có dữ liệu"),
                "CONTRIBUTING": {True: "Có", False: "Không"}.get(files.get("contributing"), "Chưa có dữ liệu"),
                "Giấy phép": {True: "Có", False: "Không"}.get(files.get("license"), "Chưa có dữ liệu"),
                "Nhánh mặc định": signal.get("default_branch") or "Chưa có dữ liệu",
                "GitHub Actions": ci,
                "Kiểm tra lúc (UTC)": signal["checked_at"],
            })
            for endpoint, message in signal["errors"].items():
                st.warning(f"{signal['repository']} · {endpoint}: {message}")
        st.dataframe(rows, hide_index=True, use_container_width=True)
        st.caption("CI xét tối đa 10 lượt GitHub Actions đã hoàn tất sau push trên nhánh mặc định. "
                   "Chỉ số này không đo độ phủ kiểm thử. Điểm hồ sơ cộng đồng đo các tệp khuyến nghị, "
                   "và lần push gần nhất không cho biết nội dung thay đổi.")


def show_repository_ranking(repos, edges, hubs, topic_ranking, communities, algorithm, source, default_topic=None):
    v = ui_vocab(source)
    method_labels = {
        **METHODS,
        "score": v["likes"],
        "view_count": v["downloads"],
    }
    st.caption(f"So sánh mức độ nổi bật của {v['entity']} theo {v['tag']} hoặc cộng đồng.")
    scope_col, method_col = st.columns([3, 2], vertical_alignment="bottom")
    scope_tag = f"Theo {v['tag']}"
    by_topic = scope_col.radio("Phạm vi", [scope_tag, "Theo cộng đồng"], horizontal=True) == scope_tag
    method = method_col.selectbox("Xếp theo tiêu chí", list(METHODS), format_func=method_labels.get)
    group_col, size_col = st.columns([3, 2], vertical_alignment="bottom")
    if by_topic:
        topic_counts = edges.tag.value_counts()
        topic_list = topic_counts.index.tolist()
        topic_idx = topic_list.index(default_topic) if default_topic in topic_list else 0
        selected = group_col.selectbox(f"{v['Tag']} để xếp hạng", topic_list, index=topic_idx,
                                format_func=lambda topic: f"{topic} ({topic_counts[topic]:,} {v['entity']})")
        focus, members = (selected,), None
        criteria_note = f"TOPSIS dùng PageRank 50%, {v['likes_l']} 30%, {v['downloads_l']} 20%."
    else:
        comm_names_rank = build_community_names(topic_ranking)
        groups = sorted(topic_ranking.community.unique())
        selected = group_col.selectbox(
            "Cộng đồng để xếp hạng", groups,
            format_func=lambda group: f"C{int(group)} — {comm_names_rank.get(int(group), group)}",
        )
        focus = tuple(sorted(topic_ranking.loc[topic_ranking.community == selected, "topic"]))
        members = tuple(communities.loc[communities.community == selected, "question_id"])
        criteria_note = f"TOPSIS dùng tỷ lệ {v['tag']} thuộc nhóm 35%, PageRank 35%, {v['likes_l']} 20%, {v['downloads_l']} 10%."
        st.caption(f"Phân hoạch {algorithm} · C{int(selected)} — {comm_names_rank.get(int(selected), selected)} · {len(focus)} {v['tag']}")
    top = size_col.select_slider(f"Số {v['entity']} hiển thị", [5, 10, 20, 30, 50], value=10)
    try:
        ranked = load_repository_ranking(repos, edges, hubs, focus, members)
    except nx.PowerIterationFailedConvergence:
        st.error("PageRank chưa hội tụ cho tập ứng viên này.")
        return
    if ranked.empty:
        st.info(f"Không có {v['entity']} phù hợp với nhóm và bộ lọc {v['category_l']} hiện tại.")
        return
    ranked = ranked.sort_values([method, "title", "question_id"], ascending=[False, True, True])
    ranked["rank"] = ranked[method].rank(method="min", ascending=False, na_option="bottom").astype(int)
    winners = ranked.loc[ranked["rank"] == 1, "title"].tolist()
    top_row = ranked.iloc[0]
    with st.container(border=True):
        w_left, w_right = st.columns([5, 2], vertical_alignment="center")
        with w_left:
            st.caption(f"Hạng #1 trong {len(ranked):,} ứng viên · {method_labels[method]}")
            st.markdown(f"### {winners[0]}")
            if len(winners) > 1:
                st.caption(f"Đồng hạng nhất với {len(winners) - 1:,} {v['entity']} khác.")
        with w_right:
            st.markdown(
                f"**{v['category']}:** `{top_row['primary_tag']}`  \n"
                f"**{v['likes']}:** {int(top_row['score']):,} · **{v['downloads']}:** {int(top_row['view_count']):,}  \n"
                f"**TOPSIS:** `{top_row['topsis']:.4f}` · **RRF:** `{top_row['rrf']:.4f}`"
            )
            if pd.notna(top_row.get("url")) and str(top_row["url"]).startswith("http"):
                st.link_button(f"Mở trên {v['platform']} ↗", str(top_row["url"]), use_container_width=True)

    columns = ["rank", "title", "primary_tag", "score", "view_count", "topsis", "rrf", "url"]
    if method in ("pagerank", "hits") and method not in columns:
        columns.insert(5, method)
    display = ranked[columns].head(top).copy()
    st.dataframe(display, hide_index=True, use_container_width=True, height=min(480, 38 * (len(display) + 1)), column_config={
        "rank": st.column_config.NumberColumn("#", width="small"),
        "title": st.column_config.TextColumn(v["Entity"], width="large"),
        "primary_tag": st.column_config.TextColumn(v["category"], width="small"),
        "score": st.column_config.NumberColumn(v["likes"], format="%,d", width="small"),
        "view_count": st.column_config.NumberColumn(v["downloads"], format="%,d", width="small"),
        "pagerank": st.column_config.NumberColumn("PageRank", format="%.2e", width="small"),
        "hits": st.column_config.NumberColumn("HITS", format="%.2e", width="small"),
        "topsis": st.column_config.NumberColumn("TOPSIS", format="%.4f", width="small"),
        "rrf": st.column_config.NumberColumn("RRF", format="%.4f", width="small"),
        "url": st.column_config.LinkColumn("Liên kết", display_text="Mở ↗", width="small"),
    })
    export_cols = ["rank", "title", "primary_tag", "score", "view_count", "pagerank", "hits",
                   "focus_tags", "relevance", "topsis", "rrf", "url"]
    st.download_button("Tải bảng xếp hạng CSV", ranked[export_cols].to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"{v['file_prefix']}-ranking.csv", mime="text/csv")
    if source == "github_api":
        show_repository_health(display)
    with st.expander("Cách tính điểm"):
        st.write(criteria_note)
        if not by_topic:
            st.write(f"{v['Tag']} trong cộng đồng: " + ", ".join(focus))
        st.write(
            f"PageRank bắt đầu lại từ {v['tag']} đã chọn hoặc các {v['tag']} của cộng đồng. HITS dùng điểm hub trên toàn mạng. "
            f"TOPSIS áp dụng log(1+x) cho {v['likes_l']} và {v['downloads_l']}. "
            f"RRF (Reciprocal Rank Fusion) cộng 1/(60 + hạng) theo từng tiêu chí nên không bị lệch bởi ngoại lệ {v['likes_l']} quá cao."
        )


dashboard_css = (ROOT / "src" / "dashboard.css").read_text(encoding="utf-8")
st.markdown(f"<style>{dashboard_css}</style>", unsafe_allow_html=True)
st.sidebar.markdown("## Stack Overflow SNA")
st.sidebar.caption("Phân tích mạng lưới câu hỏi & tag")
page = st.sidebar.radio(
    "Chế độ xem",
    ["Khám phá câu hỏi", "Phân tích topic", "Mạng hai phía"],
    format_func={
        "Khám phá câu hỏi": "Khám phá câu hỏi",
        "Phân tích topic": "Phân tích mạng Tag",
        "Mạng hai phía": "Phân tích mạng hai phía",
    }.get,
    key="dashboard_page",
)
st.sidebar.caption({
    "Khám phá câu hỏi": "Bản đồ câu hỏi tương tác & xếp hạng.",
    "Phân tích topic": "Mạng 1 phía Tag–Tag: cộng đồng, độ trung tâm, ảnh hưởng, dự đoán & tiến hóa.",
    "Mạng hai phía": "Mạng 2 phía Câu hỏi ↔ Tag: độ đo 2 phía, WebGL 33k nút, đồng cộng đồng Q_bip & Auto-Tagging.",
}[page])
default_base = os.environ.get("SNA_ANALYSIS_DIR", str(ROOT / "data"))

if page == "Khám phá câu hỏi":
    st.title("Khám phá mạng Câu hỏi Stack Overflow")
    repo_tabs = st.tabs(["Bản đồ câu hỏi", "Xếp hạng & Đánh giá"])
    with repo_tabs[0]:
        show_repository_explorer()
    with repo_tabs[1]:
        try:
            repos, edges, ranking, hubs, repo_communities, summary, manifest = load_data(default_base)
        except (FileNotFoundError, ValueError, KeyError) as e:
            st.info(f"Chưa có dữ liệu xếp hạng đã phân tích ({e}). Chạy `python -m src.prepare` và `python -m src.analyze` để kích hoạt tab này.")
        else:
            source = manifest.get("source", "unknown")
            v_rank = ui_vocab(source)
            selected_name = summary.get('algorithm', 'Louvain')
            languages = sorted(repos.primary_tag.fillna("Unknown").unique())
            selected_languages = st.multiselect(
                f"Lọc {v_rank['entity']} theo {v_rank['category_l']}",
                languages, placeholder=f"Chọn {v_rank['category_l']}...", key="ranking_languages",
            )
            filtered_repos = repos[repos.primary_tag.isin(selected_languages)] if selected_languages else repos
            if source == "synthetic":
                st.warning("DỮ LIỆU GIẢ LẬP — Chỉ dùng để kiểm tra code và dashboard, KHÔNG dùng làm kết quả nghiên cứu.")
            show_repository_ranking(
                filtered_repos, edges, hubs, ranking, repo_communities, selected_name, source,
                default_topic=st.session_state.get("explorer_resolved_topic") or st.session_state.get("explorer_topic") or None,
            )
    st.stop()

if page == "Mạng hai phía":
    st.title("Phân tích Mạng hai phía (Question ↔ Tag)")
    with st.sidebar.expander("Nguồn dữ liệu"):
        base_bip = st.text_input("Thư mục dữ liệu", value=default_base, key="bip_base_dir")
        if st.button("Đọc lại kết quả 2 phía", key="bip_reload_btn"):
            st.cache_data.clear()
            st.rerun()
    try:
        repos_b, edges_b, _, _, _, _, manifest_b = load_data(base_bip)
    except (FileNotFoundError, ValueError, KeyError) as e:
        st.error(f"Không tìm thấy dữ liệu đã xử lý: {e}")
        st.stop()
    v_b = ui_vocab(manifest_b.get("source", "stackoverflow_api"))
    bip = load_bipartite_bundle(base_bip)
    if bip is None:
        st.info("Chưa có dữ liệu phân tích mạng hai phía. Hãy chạy `python -m src.bipartite_sna --processed data/processed --out data/analysis`.")
        st.stop()
    bs = bip["summary"]
    bm1, bm2, bm3, bm4 = st.columns(4)
    bm1.metric("Tổng nút 2 phía", f"{bs['total_nodes']:,}")
    bm2.metric("Mật độ 2 phía D_bip", f"{bs['bipartite_density']:.6f}")
    bm3.metric("Thành phần khổng lồ", f"{bs['giant_component_pct']:.2f}%", delta=f"{bs['connected_components']} cụm liên thông", delta_color="off")
    bm4.metric("4-Cycle Redundancy", f"{bs['mean_question_redundancy_sampled']:.3f}", delta=f"Tag top-150: {bs['mean_tag_redundancy_top150']:.3f}", delta_color="off")
    st.caption(
        f"Phân tích trực tiếp trên ma trận liên thuộc $M \\in \\{{0,1\\}}^{{|Q|\\times|T|}}$: "
        f"**2 tập nút** = `{bs['num_questions']:,}` {v_b['entity']} + `{bs['num_tags']:,}` {v_b['tag']} · "
        f"**Cạnh** = `{bs['num_edges']:,}` liên kết gắn tag."
    )
    b_tabs = st.tabs(["Tổng quan & Độ đo 2 phía", "Bản đồ toàn mạng (WebGL)", "Đồng cộng đồng (Q_bip)", "Dự đoán & Gợi ý Tag"])
    with b_tabs[0]:
        st.markdown(
            f"- **Bậc trung bình:** `{bs['avg_tags_per_question']}` {v_b['tag']}/{v_b['entity']} · `{bs['avg_questions_per_tag']}` {v_b['entity']}/{v_b['tag']}\n"
            f"- **Công thức 2 phía:** Mật độ $D_{{\\text{{bip}}}} = \\dfrac{{|E|}}{{|Q|\\cdot|T|}}$; "
            f"Redundancy 4-chu trình (Latapy 2008) đo tỷ lệ cặp lân cận cùng chia sẻ ít nhất 1 nút khác (mạng 2 phía không có tam giác)."
        )
        if not bip["tag_metrics"].empty:
            st.subheader(f"Top 30 {v_b['Tag']} theo Độ trung tâm & 4-Cycle Redundancy (2 phía)")
            st.dataframe(
                bip["tag_metrics"].head(30), hide_index=True, use_container_width=True,
                column_config={
                    "tag": v_b["Tag"],
                    "bipartite_degree": f"Bậc 2 phía (Số {v_b['entity']})",
                    "bipartite_centrality": st.column_config.NumberColumn("Bipartite Centrality", format="%.5f"),
                    "redundancy_4cycle": st.column_config.NumberColumn("4-Cycle Redundancy", format="%.4f"),
                    "hits_authority": st.column_config.NumberColumn("HITS Authority", format="%.5f"),
                },
            )
    with b_tabs[1]:
        full_layout_path = Path(base_bip) / "analysis" / "full_network_layout.csv"
        full_bip = load_full_bipartite_layout(str(full_layout_path))
        if full_bip.empty:
            st.info("Chưa có file tọa độ `data/analysis/full_network_layout.csv`.")
        else:
            n_q_full = int((full_bip["node_type"] == "question").sum())
            n_t_full = int((full_bip["node_type"] == "tag").sum())
            st.subheader(f"Bản đồ toàn mạng hai phía ({len(full_bip):,} nút = {n_q_full:,} {v_b['entity']} + {n_t_full:,} {v_b['tag']} — WebGL)")
            show_bip_edges = st.checkbox(f"Hiển thị toàn bộ {len(edges_b):,} cạnh {v_b['Entity']}–{v_b['Tag']} (WebGL)", value=False, key="bip_mode_full_edges")
            fig_all = go.Figure()
            if show_bip_edges:
                ex_b, ey_b = load_full_bipartite_edges(str(Path(base_bip) / "processed" / "question_tags.csv"), str(full_layout_path))
                if ex_b:
                    fig_all.add_trace(go.Scattergl(
                        x=ex_b, y=ey_b, mode="lines",
                        line={"width": 0.35, "color": "rgba(148,163,184,0.18)"},
                        hoverinfo="skip", name="Cạnh Question–Tag",
                    ))
            q_part = full_bip[full_bip["node_type"] == "question"]
            t_part = full_bip[full_bip["node_type"] == "tag"]
            fig_all.add_trace(go.Scattergl(
                x=q_part["x"], y=q_part["y"], mode="markers",
                text=[f"<b>{r.label}</b><br>Loại: Câu hỏi · C{int(r.community)} · {int(r.degree)} tag" for r in q_part.itertuples(index=False)],
                hovertemplate="%{text}<extra></extra>",
                marker={"size": 3.2, "color": q_part["community"], "colorscale": "Turbo", "opacity": 0.65},
                name=f"{v_b['Entities']} ({n_q_full:,})",
            ))
            fig_all.add_trace(go.Scattergl(
                x=t_part["x"], y=t_part["y"], mode="markers",
                text=[f"<b>#{r.label}</b><br>Loại: Tag · C{int(r.community)} · {int(r.degree):,} câu hỏi" for r in t_part.itertuples(index=False)],
                hovertemplate="%{text}<extra></extra>",
                marker={
                    "size": np.clip(4.0 + 1.8 * np.log1p(t_part["degree"]), 4.0, 16.0),
                    "color": t_part["community"], "colorscale": "Turbo", "symbol": "diamond", "opacity": 0.92,
                    "line": {"width": 0.6, "color": "#111827"},
                },
                name=f"{v_b['Tags']} ({n_t_full:,})",
            ))
            fig_all.update_layout(
                height=640, margin=dict(l=0, r=0, t=10, b=0),
                legend=dict(orientation="h", y=1.02, x=0),
                xaxis=dict(visible=False), yaxis=dict(visible=False),
            )
            st.plotly_chart(fig_all, use_container_width=True)
            st.caption(f"Hiển thị đủ 100% ({len(full_bip):,} nút, bố cục igraph C DrL, tô màu theo cộng đồng: chấm tròn = {v_b['entity']}, hình thoi = {v_b['tag']}).")
            gexf_bip = Path(base_bip) / "analysis" / "bipartite_full_network.gexf"
            if gexf_bip.exists():
                st.download_button(
                    f"Tải file Gephi toàn mạng 2 phía ({gexf_bip.stat().st_size / 1048576:.1f} MB)",
                    data=gexf_bip.read_bytes(), file_name=gexf_bip.name,
                )
    with b_tabs[2]:
        so_gnn = load_attr_bimodgnn(base_bip, manifest_b.get("source", "stackoverflow_api"))
        st.subheader("Phát hiện Đồng cộng đồng 2 phía (Barber's Bipartite Modularity Q_bip)")
        st.caption(
            "So sánh phân cụm **đồng thời Câu hỏi & Tag** trực tiếp trên đồ thị 2 phía (**Attr-BiModGNN-v2**, **V1_fair + Centering**, **Bi-Leiden**, **BRIM**) "
            "với phương pháp chiếu 1-mode Leiden + bỏ phiếu theo thang đo **Barber's $Q_{\\text{bip}}$**."
        )
        cmp_table = so_gnn["comparison"] if (so_gnn is not None and not so_gnn["comparison"].empty) else bip["cocluster_cmp"]
        if not cmp_table.empty:
            cc1, cc2 = st.columns([5, 6])
            with cc1:
                fig_qb = px.bar(
                    cmp_table, x="method", y="q_bip_barber", text_auto=".4f",
                    color="q_bip_barber", color_continuous_scale="Teal",
                    labels={"method": "", "q_bip_barber": "Barber's Q_bip"},
                    title="So sánh Barber's Q_bip: Attr-BiModGNN vs Bi-Leiden / BRIM / Chiếu 1-mode",
                )
                fig_qb.update_layout(coloraxis_showscale=False, yaxis_range=[0, 1.0])
                st.plotly_chart(fig_qb, use_container_width=True)
            with cc2:
                st.dataframe(
                    cmp_table, hide_index=True, use_container_width=True,
                    column_config={
                        "method": "Phương pháp",
                        "q_bip_barber": st.column_config.NumberColumn("Q_bip", format="%.4f"),
                        "q_bip_std": st.column_config.NumberColumn("±Std", format="%.4f"),
                        "active_clusters_q": "Cụm (Q)",
                        "active_clusters_t": "Cụm (T)",
                        "seconds": st.column_config.NumberColumn("Giây", format="%.2f"),
                        "uses_text": "Văn bản",
                        "cold_start": "Cold-Start",
                    },
                )
        if so_gnn is not None:
            gr = so_gnn["results"]
            st.divider()
            st.subheader("Mô hình nghiên cứu Attr-BiModGNN v2 trên Stack Overflow")
            st.caption(
                f"Huấn luyện trực tiếp trên ma trận liên thuộc $25.162 \\times 7.833$ (`{len(gr.get('seeds', []))} seeds`, `K = {gr['k']}`, `{gr['epochs']} epochs`, `{gr.get('gpu_name', gr.get('device', 'CPU'))}`): "
                "MiniLM 384-d khử lệch tâm + TruncatedSVD 128-d + Gated Fusion + $\\mathcal{L}_{\\text{col}}/(\\sqrt{K}-1)$ + Warm-up $\\mathcal{L}_{\\text{mi}}$."
            )
            gm1, gm2, gm3, gm4 = st.columns(4)
            gm1.metric("Attr-BiModGNN-v2 Q_bip", f"{gr['q_bip_v2_mean']:.4f}", delta=f"±{gr['q_bip_v2_std']:.4f} (best {gr['q_bip_v2_best']:.4f})", delta_color="off")
            gm2.metric("V1_fair + Centering", f"{gr['q_bip_v1_fair_center_mean']:.4f}", delta=f"±{gr['q_bip_v1_fair_center_std']:.4f} (tối giản)", delta_color="off")
            gm3.metric("Cụm hoạt động (U / V)", f"{gr['active_clusters_u']} / {gr['active_clusters_v']}")
            gm4.metric("Thời gian TB / seed", f"{gr['sec_per_seed_v2']:.1f}s", delta=f"VRAM: {gr.get('peak_vram_mb', 0):.0f} MB" if gr.get("peak_vram_mb", 0) > 0 else "CPU", delta_color="off")

            blk = so_gnn.get("block_matrix")
            if blk is not None and not blk.empty:
                fig_blk = px.imshow(
                    blk, color_continuous_scale="Teal", aspect="auto",
                    labels={"x": "Tag Cluster (C_V)", "y": "Question Cluster (C_U)", "color": "Tỷ lệ cạnh"},
                    title="Ma trận khối đồng cụm C_Uᵀ A C_V chuẩn hóa theo hàng (Attr-BiModGNN-v2)",
                )
                fig_blk.update_layout(height=420)
                st.plotly_chart(fig_blk, use_container_width=True)

            st.subheader(f"Khám phá {len(so_gnn['clusters'])} Đồng cụm Attr-BiModGNN-v2 (Câu hỏi ↔ Tag)")
            st.dataframe(
                so_gnn["clusters"], hide_index=True, use_container_width=True,
                column_config={
                    "Cluster": "Cụm", "Questions": f"Số {v_b['entity']}", "Tags": f"Số {v_b['tag']}",
                    "Top Tags": f"Top {v_b['Tag']} trong cụm", "Top Questions": f"{v_b['Entity']} tiêu biểu",
                },
            )
            with st.expander("Demo Suy luận Cold-Start (Câu hỏi mới 0 cạnh → Đồng cụm Attr-BiModGNN-v2)"):
                cs1, cs2 = st.columns([3, 1])
                cs_title = cs1.text_input("Tiêu đề câu hỏi mới", value="How to fix CUDA out of memory in PyTorch DataLoader with multi-GPU?", key="so_gnn_cs_title")
                cs_pt = cs2.text_input("Tag chính gợi ý (tùy chọn)", value="pytorch", key="so_gnn_cs_pt")
                if cs_title.strip():
                    st.dataframe(predict_cold_start_preview(cs_title, cs_pt, so_gnn["clusters"]), hide_index=True, use_container_width=True)
        elif not bip["coclusters"].empty:
            st.subheader("Top 20 Đồng cụm Bi-Leiden (Câu hỏi ↔ Tag)")
            st.dataframe(
                bip["coclusters"], hide_index=True, use_container_width=True,
                column_config={
                    "cluster_id": "Cụm",
                    "questions": f"Số {v_b['entity']}",
                    "tags": f"Số {v_b['tag']}",
                    "top_tags": f"Top {v_b['Tag']} trong cụm",
                    "top_question": f"{v_b['Entity']} tiêu biểu",
                },
            )
    with b_tabs[3]:
        st.subheader(f"Dự đoán liên kết 2 phía — Gợi ý {v_b['Tag']} tự động (3-hop Auto-Tagging)")
        st.caption(f"Che giấu 1 {v_b['tag']} trên `600` {v_b['entity']} kiểm thử (có ≥ 2 tag) và dự đoán lại bằng đường đi độ dài lẻ (3-hop) trên mạng 2 phía.")
        if not bip["lp_eval"].empty:
            lp1, lp2 = st.columns([5, 6])
            with lp1:
                fig_blp = px.bar(
                    bip["lp_eval"], x="method", y="roc_auc", text_auto=".4f",
                    color="roc_auc", color_continuous_scale="Teal",
                    labels={"method": "", "roc_auc": "ROC-AUC"},
                    title="ROC-AUC Dự đoán cạnh Câu hỏi → Tag (3-hop Bipartite)",
                )
                fig_blp.update_layout(coloraxis_showscale=False, yaxis_range=[0, 1.05])
                st.plotly_chart(fig_blp, use_container_width=True)
            with lp2:
                st.dataframe(
                    bip["lp_eval"][["method", "roc_auc", "recall_at_5", "recall_at_10"]],
                    hide_index=True, use_container_width=True,
                    column_config={
                        "method": "Độ đo 2 phía",
                        "roc_auc": st.column_config.NumberColumn("ROC-AUC", format="%.4f"),
                        "recall_at_5": st.column_config.NumberColumn("Recall@5", format="%.2%"),
                        "recall_at_10": st.column_config.NumberColumn("Recall@10", format="%.2%"),
                    },
                )
        if not bip["lp_examples"].empty:
            with st.expander("Xem 30 mẫu kiểm thử che giấu 1 tag (Auto-Tagging Holdout)"):
                st.dataframe(
                    bip["lp_examples"], hide_index=True, use_container_width=True,
                    column_config={
                        "question_id": "ID", "title": v_b["Entity"], "known_tags": "Tag giữ lại",
                        "hidden_tag": "Tag bị ẩn", "top5_predicted": "Top 5 dự đoán (3-hop RA)", "hit_at_5": "Hit@5",
                    },
                )
        st.subheader(f"Thử nghiệm trực tiếp — Gợi ý {v_b['Tag']} thiếu cho 1 {v_b['entity']} bất kỳ (3-hop RA)")
        q_opts = repos_b.sort_values("score", ascending=False).head(300)
        q_label_map = dict(zip(q_opts["question_id"].astype(str), q_opts["title"].astype(str)))
        picked_qid = st.selectbox(
            f"Chọn {v_b['entity']} để gợi ý thêm {v_b['tag']}",
            list(q_label_map.keys()),
            format_func=lambda qid: f"#{qid} — {q_label_map[qid][:95]}",
            key="bip_auto_tag_q",
        )
        if picked_qid:
            cur_tags = sorted(edges_b.loc[edges_b["question_id"].astype(str) == str(picked_qid), "tag"].astype(str).unique().tolist())
            st.caption(f"Tag hiện có ({len(cur_tags)}): " + ", ".join(f"`{t}`" for t in cur_tags))
            rec_tags = recommend_tags_live(edges_b, picked_qid, top_k=5)
            if not rec_tags.empty:
                st.dataframe(
                    rec_tags, hide_index=True, use_container_width=True,
                    column_config={
                        "tag": f"{v_b['Tag']} gợi ý",
                        "ra_3hop_score": st.column_config.NumberColumn("Điểm 3-hop RA", format="%.5f"),
                        "tag_questions": f"Độ phổ biến (Số {v_b['entity']})",
                    },
                )
    st.stop()

st.title("Phân tích mạng Tag Stack Overflow")
with st.sidebar.expander("Nguồn dữ liệu"):
    base = st.text_input("Thư mục dữ liệu", value=default_base)
    if st.button("Đọc lại kết quả phân tích"):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()
try:
    repos, edges, ranking, hubs, repo_communities, summary, manifest = load_data(base)
    G = load_graph(base)
except (FileNotFoundError, ValueError, KeyError) as e:
    st.error(f"Không tìm thấy bộ dữ liệu đã xử lý: {e}")
    st.code("python -m src.prepare --db data/stackoverflow.db\npython -m src.analyze\nstreamlit run app.py")
    st.stop()

choices = {item['algorithm_key']: item for item in summary.get('comparisons', [])
           if item.get('algorithm_key') and item.get('status') in ('COMPLETED','TRUNCATED')
           and (Path(base)/'analysis'/f"topic_communities_{item['algorithm_key']}.csv").exists()}
selected_algorithm = summary.get('algorithm_key', 'louvain')
selected_quality = summary.get('modularity', summary.get('louvain_modularity', 0))
selected_name = summary.get('algorithm','Louvain')
graph_file = Path(base)/'analysis'/'topic_network.gexf'
if choices:
    selected_algorithm = st.sidebar.selectbox('Thuật toán cộng đồng', list(choices),
        index=list(choices).index(selected_algorithm) if selected_algorithm in choices else 0,
        format_func=lambda key: choices[key]['algorithm'], key='community_algorithm')
    selected_result = choices[selected_algorithm]
    topic_members, repo_communities = load_partition(base, selected_algorithm)
    labels = topic_members.set_index('topic').community
    ranking = ranking.copy()
    ranking['community'] = ranking.topic.map(labels)
    if ranking.community.isna().any():
        st.error('Phân hoạch không phủ đủ topic. Hãy chạy lại src.analyze trên cùng bộ dữ liệu.')
        st.stop()
    selected_quality = selected_result['modularity']
    selected_name = selected_result['algorithm']
    graph_file = Path(base)/'analysis'/f'topic_network_{selected_algorithm}.gexf'
    if selected_result['status'] == 'TRUNCATED':
        st.warning('Girvan–Newman đã chạm giới hạn: đây là phân hoạch tốt nhất trong các bước đã xét, chưa xét hết quá trình phân tách.')
    status_vi = {"COMPLETED": "Hoàn tất", "TRUNCATED": "Giới hạn bước"}.get(selected_result["status"], selected_result["status"])
    st.sidebar.caption(f"{selected_name} · {status_vi}")
else:
    st.sidebar.info('Kết quả cũ: chạy lại python -m src.analyze để bổ sung Leiden và Girvan–Newman.')

source = manifest.get("source", "unknown")
v = ui_vocab(source)
if source == "synthetic":
    st.warning("DỮ LIỆU GIẢ LẬP — Chỉ dùng để kiểm tra code và dashboard, KHÔNG dùng làm kết quả nghiên cứu.")
elif not manifest.get("minimum_20000_questions_met"):
    st.warning(f"Bộ dữ liệu thực hiện có dưới 20.000 {v['entity']} hợp lệ; chưa đạt mục tiêu bài tập.")

languages = sorted(repos.primary_tag.fillna("Unknown").unique())
selected_languages = st.sidebar.multiselect(
    f"Lọc {v['category_l']} (bảng {v['entity']})",
    languages, placeholder=f"Chọn {v['category_l']}...",
)
filtered_repos = repos[repos.primary_tag.isin(selected_languages)] if selected_languages else repos
m1, m2, m3, m4 = st.columns(4)
m1.metric(v["Entities"], f"{len(repos):,}")
m2.metric(f"Liên kết {v['Entity']}–{v['Tag']}", f"{len(edges):,}")
m3.metric(f"{v['Tag']} duy nhất", f"{summary['all_unique_tags']:,}")
m4.metric("Cộng đồng", int(ranking.community.nunique()))
st.caption(f"Phân hoạch đang xem: {selected_name} · trên mạng {v['Tag']}–{v['Tag']} có trọng số Jaccard.")

tabs = st.tabs([
    "Tổng quan", f"Đồ thị {v['tag']}", "Độ trung tâm", "Cộng đồng",
    "Ảnh hưởng", "Dự đoán", "Tiến hóa",
    f"Gợi ý {v['entity']}", "Dữ liệu",
])
with tabs[0]:
    left, right = st.columns(2)
    with left:
        freq = edges.groupby("tag").question_id.nunique().nlargest(15).sort_values()
        fig = px.bar(x=freq.values, y=freq.index, orientation="h",
                     labels={"x": v["Entities"], "y": v["Tag"]}, title=f"15 {v['tag']} phổ biến nhất")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig2 = px.histogram(
            ranking, x="degree", nbins=25,
            labels={"degree": "Bậc (Degree)", "count": f"Số {v['tag']}"},
            title=f"Phân bố bậc (Degree) trên mạng {v['Tag']}",
        )
        fig2.update_yaxes(title_text=f"Số {v['tag']}")
        st.plotly_chart(fig2, use_container_width=True)
    st.info(
        f"**Tóm tắt mạng {v['Tag']}–{v['Tag']}:** {summary['nodes']:,} nút tag · {summary['edges']:,} cạnh đồng xuất hiện · "
        f"Mật độ **{summary['density']:.4f}** · Cụm liên thông chính **{summary.get('giant_component_nodes', 0)}/{summary['nodes']}** nút · "
        f"Modularity ({selected_name}) **{selected_quality:.4f}** ({int(ranking.community.nunique())} cộng đồng)."
    )

    st.subheader("Giới thiệu 2 đồ thị & Nguồn dữ liệu")
    sampling = manifest.get("sampling") or {}
    api_url = sampling.get("api") or "https://api.stackexchange.com/2.3/questions"
    last_prep = str(manifest.get("generated_at_utc") or "—")[:19].replace("T", " ")
    last_ana = str(summary.get("created_at_utc") or "—")[:19].replace("T", " ")
    st.markdown(
        f"| Đồ thị | Loại cạnh | Nút (Nodes) | Cạnh (Edges) |\n"
        f"|---|---|---|---|\n"
        f"| **1. Mạng hai phía {v['Entity']}–{v['Tag']}** | Có hướng (HITS) / Vô hướng (PPR, Coverage) | {len(repos):,} {v['entity']} + {summary['all_unique_tags']:,} {v['tag']} | {len(edges):,} liên kết {v['entity']} gắn {v['tag']} |\n"
        f"| **2. Mạng đồng xuất hiện {v['Tag']}–{v['Tag']}** | Vô hướng, trọng số Jaccard (Có hướng Weighted Cascade cho IC/LT) | {summary['nodes']:,} {v['tag']} phổ biến nhất | {summary['edges']:,} cặp {v['tag']} xuất hiện chung câu hỏi |"
    )
    st.caption(
        f"**Nguồn thu thập:** `{api_url}` (site `{sampling.get('site', 'stackoverflow')}`, sắp xếp theo `{sampling.get('sort', 'votes')}`, "
        f"lọc `score ≥ {MIN_SCORE}`, `views ≥ {MIN_VIEWS}` từ `{int(manifest.get('raw_question_count', len(repos))):,}` bản ghi thô → `{len(repos):,}` bản ghi sạch).  \n"
        f"**Last access (UTC):** tiền xử lý `{last_prep}Z` · phân tích SNA `{last_ana}Z`."
    )

    st.subheader("Công thức cách tính các độ đo")
    f_left, f_right = st.columns(2)
    with f_left:
        st.markdown(
            "- **Degree Centrality:** $C_D(v) = \\dfrac{\\deg(v)}{n - 1}$\n"
            "- **Betweenness Centrality:** $C_B(v) = \\sum_{s \\neq v \\neq t} \\dfrac{\\sigma_{st}(v)}{\\sigma_{st}}$\n"
            "- **Closeness Centrality:** $C_C(v) = \\dfrac{n - 1}{\\sum_{u \\neq v} d(v, u)}$\n"
            "- **Eigenvector Centrality:** $A x = \\lambda x$ (ma trận kề trọng số Jaccard)\n"
            "- **Clustering Coefficient:** $C_i = \\dfrac{2 e_i}{k_i (k_i - 1)}$"
        )
    with f_right:
        st.markdown(
            "- **PageRank (có trọng số):** $PR(v) = \\dfrac{1-d}{n} + d \\sum_{u \\in N(v)} PR(u)\\dfrac{w(u,v)}{\\sum_{x \\in N(u)} w(u,x)}$ ($d = 0.85$)\n"
            "- **HITS (mạng hai phía $Q \\to T$):** $a(t) \\propto \\sum_{q \\to t} h(q)$, $\\; h(q) \\propto \\sum_{q \\to t} a(t)$\n"
            "- **Jaccard (cạnh & TB nút):** $w(u,v) = \\dfrac{|Q_u \\cap Q_v|}{|Q_u \\cup Q_v|}$, $\\; \\overline{J}(u) = \\dfrac{1}{\\deg(u)}\\sum_{v \\in N(u)} w(u,v)$\n"
            "- **Modularity ($Q = \\sum_u q_u$):** $q_u = \\dfrac{k_u^{\\text{in}}}{2m} - \\dfrac{k_u K_{c_u}}{(2m)^2}$"
        )
    st.caption(f"Chỉ tiêu Path Length/Diameter tính trên thành phần liên thông lớn nhất ({summary.get('giant_component_nodes', 0)}/{summary['nodes']} nút); chế độ Khám phá câu hỏi dùng phép chiếu đối ngẫu Question–Question vô hướng cục bộ.")
with tabs[1]:
    max_nodes = st.slider(f"Hiển thị số {v['tag']} lớn nhất", min_value=10, max_value=max(10, min(150, len(G))), value=min(75, max(10, len(G))))
    st.plotly_chart(graph_chart(G, ranking, max_nodes, entity_label=v["Entities"]), use_container_width=True)
    st.caption("Màu đại diện community; kích thước theo tần suất xuất hiện; chỉ hiển thị đồ thị con để tránh quá tải giao diện.")
    st.download_button(f"Tải đồ thị {v['tag']} GEXF", data=graph_file.read_bytes(), file_name=graph_file.name)

    full_layout_path = Path(base) / "analysis" / "full_network_layout.csv"
    full_bip = load_full_bipartite_layout(str(full_layout_path))
    if not full_bip.empty:
        st.divider()
        n_q_full = int((full_bip["node_type"] == "question").sum())
        n_t_full = int((full_bip["node_type"] == "tag").sum())
        st.subheader(f"Bản đồ toàn mạng hai phía ({len(full_bip):,} nút = {n_q_full:,} {v['entity']} + {n_t_full:,} {v['tag']} — WebGL)")
        show_bip_edges = st.checkbox(f"Hiển thị toàn bộ {len(edges):,} cạnh {v['Entity']}–{v['Tag']} (WebGL)", value=False, key="so_full_edges")
        fig_all = go.Figure()
        if show_bip_edges:
            ex_b, ey_b = load_full_bipartite_edges(str(Path(base) / "processed" / "question_tags.csv"), str(full_layout_path))
            if ex_b:
                fig_all.add_trace(go.Scattergl(
                    x=ex_b, y=ey_b, mode="lines",
                    line={"width": 0.35, "color": "rgba(148,163,184,0.18)"},
                    hoverinfo="skip", name="Cạnh Question–Tag",
                ))
        q_part = full_bip[full_bip["node_type"] == "question"]
        t_part = full_bip[full_bip["node_type"] == "tag"]
        fig_all.add_trace(go.Scattergl(
            x=q_part["x"], y=q_part["y"], mode="markers",
            text=[f"<b>{r.label}</b><br>Loại: Câu hỏi · C{int(r.community)} · {int(r.degree)} tag" for r in q_part.itertuples(index=False)],
            hovertemplate="%{text}<extra></extra>",
            marker={"size": 3.2, "color": q_part["community"], "colorscale": "Turbo", "opacity": 0.65},
            name=f"{v['Entities']} ({n_q_full:,})",
        ))
        fig_all.add_trace(go.Scattergl(
            x=t_part["x"], y=t_part["y"], mode="markers",
            text=[f"<b>#{r.label}</b><br>Loại: Tag · C{int(r.community)} · {int(r.degree):,} câu hỏi" for r in t_part.itertuples(index=False)],
            hovertemplate="%{text}<extra></extra>",
            marker={
                "size": np.clip(4.0 + 1.8 * np.log1p(t_part["degree"]), 4.0, 16.0),
                "color": t_part["community"], "colorscale": "Turbo", "symbol": "diamond", "opacity": 0.92,
                "line": {"width": 0.6, "color": "#111827"},
            },
            name=f"{v['Tags']} ({n_t_full:,})",
        ))
        fig_all.update_layout(
            height=640, margin=dict(l=0, r=0, t=10, b=0),
            legend=dict(orientation="h", y=1.02, x=0),
            xaxis=dict(visible=False), yaxis=dict(visible=False),
        )
        st.plotly_chart(fig_all, use_container_width=True)
        st.caption(
            f"Hiển thị đủ 100% ({len(full_bip):,} nút trên mạng hai phía {v['Entity']}–{v['Tag']}, "
            f"bố cục igraph C DrL, tô màu theo cộng đồng Leiden: chấm tròn = {v['entity']}, hình thoi = {v['tag']})."
        )
with tabs[2]:
    pr_scores = nx.pagerank(G, weight="weight") if G.number_of_nodes() else {}
    comm_of = dict(zip(ranking["topic"], ranking["community"]))
    w_deg = dict(G.degree(weight="weight"))
    two_m = sum(w_deg.values())
    comm_tot = {}
    for node, kw in w_deg.items():
        cid_n = comm_of.get(node)
        comm_tot[cid_n] = comm_tot.get(cid_n, 0.0) + kw
    mod_contrib = {}
    for node in G:
        if two_m <= 0:
            mod_contrib[node] = 0.0
            continue
        cid_n = comm_of.get(node)
        k_in = sum(float(d.get("weight", 1.0)) for nbr, d in G[node].items() if comm_of.get(nbr) == cid_n)
        mod_contrib[node] = (k_in / two_m) - (w_deg[node] * comm_tot.get(cid_n, 0.0)) / (two_m * two_m)

    cent_df = ranking.copy()
    cent_df["pagerank"] = cent_df["topic"].map(pr_scores).fillna(0.0)
    cent_df["avg_jaccard"] = np.where(cent_df["degree"] > 0, cent_df["weighted_degree"] / cent_df["degree"], 0.0)
    cent_df["modularity"] = cent_df["topic"].map(mod_contrib).fillna(0.0)

    sort_opts = {
        "degree_centrality": "Degree Centrality",
        "betweenness": "Betweenness",
        "closeness": "Closeness",
        "eigenvector": "Eigenvector",
        "pagerank": "PageRank",
        "authority_score": "HITS (Authority)",
        "clustering_coefficient": "Clustering",
        "avg_jaccard": "Jaccard TB",
        "modularity": "Modularity (đóng góp nút)",
    }
    c_sort, _ = st.columns([2, 3])
    metric = c_sort.selectbox("Sắp xếp theo", list(sort_opts), format_func=sort_opts.get)
    show_cols = [
        "topic", "degree_centrality", "weighted_degree", "betweenness", "closeness",
        "eigenvector", "pagerank", "authority_score", "clustering_coefficient",
        "avg_jaccard", "modularity",
    ]
    st.dataframe(
        cent_df.sort_values(metric, ascending=False)[show_cols].head(100),
        use_container_width=True, hide_index=True,
        column_config={
            "topic": v["Tag"],
            "degree_centrality": st.column_config.NumberColumn("Degree", format="%.4f"),
            "weighted_degree": st.column_config.NumberColumn("Weighted Deg", format="%.4f"),
            "betweenness": st.column_config.NumberColumn("Betweenness", format="%.4f"),
            "closeness": st.column_config.NumberColumn("Closeness", format="%.4f"),
            "eigenvector": st.column_config.NumberColumn("Eigenvector", format="%.4f"),
            "pagerank": st.column_config.NumberColumn("PageRank", format="%.4f"),
            "authority_score": st.column_config.NumberColumn("HITS", format="%.4f"),
            "clustering_coefficient": st.column_config.NumberColumn("Clustering", format="%.4f"),
            "avg_jaccard": st.column_config.NumberColumn("Jaccard", format="%.4f"),
            "modularity": st.column_config.NumberColumn("Modularity", format="%.4f"),
        },
    )
    st.caption(
        f"Đồ thị Tag–Tag (Nút = {v['Tag']}, Cạnh = đồng xuất hiện, trọng số Jaccard): "
        f"**PageRank** tính có trọng số trên mạng Tag; **HITS** là điểm Authority từ mạng hai phía {v['Entity']} → {v['Tag']}; "
        f"**Jaccard** là trọng số Jaccard trung bình các cạnh kề của nút; "
        f"**Modularity** là đóng góp cục bộ $q_u$ vào tổng Modularity ({selected_name}: **{selected_quality:.4f}**, $\\sum q_u = Q$)."
    )
    st.subheader(f"{v['Entity']} Hub Ranking (HITS)")
    st.dataframe(hubs.sort_values("hub_score", ascending=False).head(30), use_container_width=True, hide_index=True,
                 column_config={"title": st.column_config.TextColumn(v["Entity"], width="large"), "hub_score": st.column_config.NumberColumn("HITS Hub", format="%.4f")})
with tabs[3]:
    comm_names = build_community_names(ranking)
    c1, c2 = st.columns([3, 3])
    with c1:
        comm_summary = (
            ranking.groupby("community")
            .agg(tags=("topic", "count"), question_occurrences=("question_count", "sum"))
            .reset_index()
        )
        comm_summary.insert(1, "name", comm_summary["community"].astype(int).map(comm_names))
        st.dataframe(
            comm_summary, hide_index=True, use_container_width=True,
            column_config={
                "community": st.column_config.NumberColumn("CĐ", width="small"),
                "name": st.column_config.TextColumn("Tên cộng đồng", width="medium"),
                "tags": f"Số {v['tag']}",
                "question_occurrences": f"Lượt {v['entity']}",
            },
        )
    with c2:
        comparison = pd.DataFrame(summary["comparisons"]).copy()
        if "status" in comparison:
            comparison["status"] = comparison["status"].map({"COMPLETED": "Hoàn tất", "TRUNCATED": "Giới hạn bước"}).fillna(comparison["status"])
        columns = ["algorithm", "status", "communities", "modularity", "seconds"]
        st.dataframe(comparison[[column for column in columns if column in comparison]], hide_index=True, use_container_width=True,
                     column_config={"algorithm": "Thuật toán", "status": "Trạng thái", "communities": "CĐ",
                                    "modularity": st.column_config.NumberColumn("Modularity", format="%.4f"),
                                    "seconds": st.column_config.NumberColumn("Thời gian (s)", format="%.2f")})
        st.caption('Cùng đồ thị gốc, modularity có trọng số Jaccard. GN dùng đường đi không trọng số để chọn cạnh xóa.')
    cid = st.selectbox(
        "Xem cộng đồng", sorted(ranking.community.unique()),
        format_func=lambda c: f"C{int(c)} — {comm_names.get(int(c), c)}",
    )
    st.dataframe(ranking[ranking.community == cid][["topic", "question_count", "degree", "betweenness"]].sort_values("question_count", ascending=False), hide_index=True, use_container_width=True,
                 column_config={"topic": v["Tag"], "question_count": f"Số {v['entity']}", "degree": "Bậc",
                                "betweenness": st.column_config.NumberColumn("Betweenness", format="%.4f")})
    st.subheader(f"{v['Entity']} được gán vào cộng đồng")
    st.caption(f"Gán theo cộng đồng xuất hiện nhiều nhất trong các {v['tag']} hợp lệ của mỗi {v['entity']}. Cộng đồng 0 là chưa phân loại.")
    repo_counts = (repo_communities.community.value_counts().rename_axis("community")
                   .reset_index(name="questions").sort_values("community"))
    repo_counts.insert(1, "name", repo_counts["community"].astype(int).map(comm_names).fillna("Khác"))
    st.dataframe(
        repo_counts, hide_index=True, use_container_width=True,
        column_config={"community": "CĐ", "name": "Tên cộng đồng", "questions": f"Số {v['entity']}"},
    )
    comm_opts = sorted(repo_communities.community.unique())
    default_comm_idx = comm_opts.index(1) if 1 in comm_opts else 0
    repo_cid = st.selectbox(
        f"Xem {v['entity']} theo cộng đồng", comm_opts, index=default_comm_idx,
        format_func=lambda c: "C0 — Chưa phân loại" if c == 0 else f"C{int(c)} — {comm_names.get(int(c), c)}",
    )
    repo_by_community = repo_communities[repo_communities.community == repo_cid].sort_values(
        ["community_confidence", "score"], ascending=False
    ).head(300).copy()
    q_cols = [c for c in ("title", "primary_tag", "score", "view_count", "community_confidence", "tag_coverage", "url") if c in repo_by_community.columns]
    st.dataframe(repo_by_community[q_cols], hide_index=True, use_container_width=True,
                 column_config={
                     "title": st.column_config.TextColumn(v["Entity"], width="large"),
                     "primary_tag": st.column_config.TextColumn(v["category"], width="small"),
                     "score": st.column_config.NumberColumn(v["likes"], format="%,d", width="small"),
                     "view_count": st.column_config.NumberColumn(v["downloads"], format="%,d", width="small"),
                     "community_confidence": st.column_config.NumberColumn("Độ tin cậy", format="%.2f", width="small"),
                     "tag_coverage": st.column_config.NumberColumn("Độ phủ tag", format="%.2f", width="small"),
                     "url": st.column_config.LinkColumn("Liên kết", display_text="Mở ↗", width="small"),
                 })

    gnn_bundle = load_attr_bimodgnn(base, source) if source == "huggingface_api" else None
    if gnn_bundle is not None:
        st.divider()
        st.subheader("Phát hiện Đồng cộng đồng 2 phía — Attr-BiModGNN v2 (Model ↔ Tag)")
        res = gnn_bundle["results"]
        st.caption(
            "Huấn luyện trực tiếp trên đồ thị hai phía có thuộc tính (Nút U = Model, Nút V = Tag, Cạnh = Model gắn Tag) "
            "bằng Bipartite Residual GNN + Gated Fusion (MiniLM 384-d + Structural SVD 128-d), tối ưu trực tiếp Barber's Bipartite Modularity Q_bip."
        )
        g1, g2, g3, g4 = st.columns(4)
        g1.metric("Barber's Q_bip", f"{res['q_bip']:.4f}")
        g2.metric("Đồng cụm hoạt động", f"{res['active_clusters_u']} / {res['k']}")
        g3.metric("Quy mô 2 phía (U / V)", f"{res['num_u']:,} / {res['num_v']:,}")
        g4.metric("Cạnh Model–Tag", f"{res['num_edges']:,}")

        cmp_df = gnn_bundle["comparison"]
        if not cmp_df.empty:
            proj_q = evaluate_projection_q_bip(edges, ranking[["topic", "community"]], repo_communities)
            cmp_view = pd.concat([
                cmp_df,
                pd.DataFrame([{
                    "Phương pháp": f"{selected_name} (Chiếu 1-mode + bỏ phiếu)",
                    "Q_bip (Barber)": proj_q,
                    "Cụm hoạt động (U/V)": f"{int(ranking.community.nunique())}/{int(ranking.community.nunique())}",
                    "Thời gian (s)": round(float(choices[selected_algorithm]["seconds"]), 2) if choices and selected_algorithm in choices else None,
                    "Dùng ngữ nghĩa": "Không",
                    "Hỗ trợ Cold-Start": "Không",
                }]),
            ], ignore_index=True)
            b1, b2 = st.columns([3, 2])
            with b1:
                fig_gnn = px.bar(
                    cmp_view, x="Phương pháp", y="Q_bip (Barber)", text_auto=".4f",
                    color="Q_bip (Barber)", color_continuous_scale="Teal",
                    title="So sánh Barber's Bipartite Modularity (Q_bip) trên mạng 2 phía",
                )
                fig_gnn.update_layout(coloraxis_showscale=False, xaxis_title="", yaxis_title="Q_bip (Barber)")
                st.plotly_chart(fig_gnn, use_container_width=True)
            with b2:
                st.dataframe(cmp_view, hide_index=True, use_container_width=True)

        cls_df = gnn_bundle["clusters"].copy()
        st.subheader(f"Khám phá {len(cls_df)} Đồng cụm (Co-Clusters: Model & Tag)")
        fig_cls = px.bar(
            cls_df.sort_values("Models", ascending=True),
            x="Models", y=cls_df.sort_values("Models", ascending=True)["Cluster"].astype(str).map(lambda c: f"Cluster {c}"),
            orientation="h", text="Models",
            hover_data=["Tags", "Top Tags"],
            labels={"x": "Số Model", "y": "Đồng cụm"},
            title="Phân bố số Model trên 16 đồng cụm Attr-BiModGNN v2",
        )
        st.plotly_chart(fig_cls, use_container_width=True)
        st.dataframe(cls_df, hide_index=True, use_container_width=True)

        with st.expander("Demo Suy luận Cold-Start (Model mới 0 cạnh → Đồng cụm)"):
            cs1, cs2 = st.columns(2)
            cs_name = cs1.text_input("Tên model mới", value="demo/Qwen3-32B-Reasoning-Q4_K_M-GGUF", key="gnn_cs_name")
            cs_desc = cs2.text_input("Pipeline / Mô tả", value="Pipeline: text-generation | Library: gguf", key="gnn_cs_desc")
            if cs_name.strip():
                cs_pred = predict_cold_start_preview(cs_name, cs_desc, cls_df)
                st.dataframe(cs_pred, hide_index=True, use_container_width=True)
                st.caption(
                    "Chế độ xem nhanh không cần GPU (so khớp ngữ nghĩa từ khóa với 16 đồng cụm đã huấn luyện). "
                    "Checkpoint neural đầy đủ đã lưu tại `data/analysis/attr_bimodgnn/hf_attr_bimodgnn_final.pt` "
                    "(cài `torch` + `sentence-transformers` để chạy suy luận neural `predict_cold_start_u`)."
                )
with tabs[4]:
    im_bundle = load_influence(base)
    if im_bundle is None:
        st.info("Chưa có dữ liệu Tối ưu hóa ảnh hưởng. Hãy chạy lại `python -m src.analyze --processed data/processed --out data/analysis`.")
    else:
        im_curves, im_seeds, repo_cov = im_bundle
        st.subheader(f"1. Tối ưu hóa ảnh hưởng trên mạng {v['Tag']} (IC / LT)")
        st.caption(
            f"Đồ thị có hướng dựng từ mạng {v['Tag']}–{v['Tag']} (node = {v['tag']}, cạnh = đồng xuất hiện) với trọng số Weighted Cascade "
            "p(u→v) = w(u,v) / Σw(x,v). Kết quả phản ánh độ lan tỏa cấu trúc, không phải lan truyền người dùng theo thời gian."
        )
        im_c1, im_c2, im_c3 = st.columns([2, 2, 1])
        with im_c1:
            im_model = st.radio(
                "Mô hình lan truyền",
                ["ic", "lt"],
                horizontal=True,
                format_func=lambda m: "Independent Cascade (IC)" if m == "ic" else "Linear Threshold (LT)",
                key="im_model",
            )
        with im_c2:
            im_prob = st.selectbox(
                "Xác suất lan truyền cạnh",
                ["weighted_cascade", "conditional"],
                format_func=lambda p: "Weighted Cascade · w(u,v)/Σw (tính sẵn)" if p == "weighted_cascade"
                else "Có điều kiện · scale × shared/freq(u) (live)",
                key="im_prob_mode",
            )
        im_scale = 0.25
        im_mc_default = int((summary.get("influence") or {}).get("mc", 100))
        im_mc = im_mc_default
        if im_prob == "conditional":
            s1, s2 = st.columns(2)
            with s1:
                im_scale = st.slider("Hệ số tỷ lệ scale", min_value=0.05, max_value=1.0, value=0.25, step=0.05, key="im_scale")
            with s2:
                im_mc = st.slider("Số lần Monte Carlo", min_value=30, max_value=200, value=100, step=10, key="im_mc")
            im_curves, im_seeds, live_summary = run_live_topic_influence(base, im_prob, im_scale, 10, im_mc)
            im_meta_source = live_summary
        else:
            im_meta_source = summary.get("influence") or {}

        model_curves = im_curves[im_curves.model == im_model].copy()
        max_k = int(model_curves["k"].max()) if not model_curves.empty else 1
        with im_c3:
            im_k = st.slider("Số hạt giống k", min_value=1, max_value=max(1, max_k), value=max(1, max_k), key="im_k")

        if not model_curves.empty:
            method_labels = {
                "celf": "CELF (Greedy tối ưu)",
                "degree": "Top-k Degree",
                "pagerank": "Top-k PageRank",
                "betweenness": "Top-k Betweenness",
                "frequency": f"Top-k Tần suất {v['entity']}",
            }
            view_curves = model_curves[model_curves["k"] <= im_k].copy()
            view_curves["Phương pháp"] = view_curves["method"].map(method_labels).fillna(view_curves["method"])
            prob_title = "Weighted Cascade" if im_prob == "weighted_cascade" else f"Conditional (scale={im_scale:.2f}, mc={im_mc})"
            fig_im = px.line(
                view_curves, x="k", y="expected_spread", color="Phương pháp", markers=True,
                labels={"k": "Số hạt giống k", "expected_spread": f"Số {v['tag']} lan tỏa kỳ vọng σ(S)"},
                title=f"Đường cong lan tỏa ({'IC' if im_model == 'ic' else 'LT'}) · {prob_title}",
            )
            st.plotly_chart(fig_im, use_container_width=True)

            at_k = model_curves[model_curves["k"] == im_k].set_index("method")
            celf_row = at_k.loc["celf"] if "celf" in at_k.index else None
            deg_row = at_k.loc["degree"] if "degree" in at_k.index else None
            if celf_row is not None:
                celf_seeds_k = im_seeds[(im_seeds.model == im_model) & (im_seeds.method == "celf") & (im_seeds["rank"] <= im_k)].copy()
                # Recompute community coverage against the currently selected community partition in the sidebar
                celf_seeds_k["community"] = celf_seeds_k["topic"].map(ranking.set_index("topic").community).fillna(celf_seeds_k["community"]).astype(int)
                deg_seeds_k = im_seeds[(im_seeds.model == im_model) & (im_seeds.method == "degree") & (im_seeds["rank"] <= im_k)]
                deg_comms = int(deg_seeds_k["topic"].map(ranking.set_index("topic").community).dropna().nunique())
                celf_comms = int(celf_seeds_k["community"].nunique())

                k1, k2, k3 = st.columns(3)
                delta_spread = round(float(celf_row["expected_spread"] - deg_row["expected_spread"]), 2) if deg_row is not None else None
                k1.metric("Lan tỏa CELF σ(S)", f"{celf_row['expected_spread']:.2f} ({celf_row['spread_pct']:.1f}%)",
                          delta=f"{delta_spread:+.2f} so với Degree" if delta_spread is not None else None)
                k2.metric("Cộng đồng phủ (CELF)", f"{celf_comms} / {int(ranking.community.nunique())}",
                          delta=f"{celf_comms - deg_comms:+d} so với Degree")
                im_meta = (im_meta_source or {}).get("models", {}).get(im_model, {})
                if im_meta:
                    k3.metric("Lượt đánh giá CELF", f"{im_meta.get('celf_evals', 0):,}",
                              delta=f"Naive Greedy: {im_meta.get('naive_greedy_evals', 0):,}", delta_color="off")

                st.dataframe(
                    celf_seeds_k[["rank", "topic", "community", "question_count", "marginal_gain", "expected_spread"]],
                    use_container_width=True, hide_index=True,
                    column_config={
                        "rank": "Bước k", "topic": f"{v['Tag']} hạt giống", "community": "Cộng đồng",
                        "question_count": f"Số {v['entity']}", "marginal_gain": "Tăng thêm Δσ", "expected_spread": "Tổng lan tỏa σ(S)",
                    },
                )
                st.plotly_chart(
                    graph_chart(G, ranking, max_nodes=min(90, len(G)), highlight_seeds=celf_seeds_k["topic"].tolist(), entity_label=v["Entities"]),
                    use_container_width=True,
                )
                st.caption(f"Ngôi sao đỏ là các {v['tag']} hạt giống do CELF chọn trên đồ thị {v['Tag']}–{v['Tag']}.")

        if not repo_cov.empty:
            st.divider()
            st.subheader(f"2. Độ phủ tối đa chọn k {v['Entity']} (Mạng hai phía {v['Entity']}–{v['Tag']})")
            st.caption(f"Đồ thị hai phía (node = {v['entity']} và {v['tag']}, cạnh = {v['entity']} gắn {v['tag']}): chọn k {v['entity']} sao cho phủ được nhiều {v['tag']} nhất.")
            cov_labels = {
                "greedy_coverage": "Greedy Maximum Coverage",
                "top_score": f"Top-k {v['likes']}",
                "top_hits_hub": "Top-k HITS Hub",
            }
            cov_view = repo_cov.copy()
            cov_view["Phương pháp"] = cov_view["method"].map(cov_labels).fillna(cov_view["method"])
            fig_cov = px.line(
                cov_view, x="k", y="tags_covered", color="Phương pháp", markers=True,
                labels={"k": f"Số {v['entity']} k", "tags_covered": f"Số {v['tag']} phủ được"},
                title=f"So sánh độ phủ {v['tag']} khi chọn k {v['Entity']} hạt giống",
            )
            st.plotly_chart(fig_cov, use_container_width=True)
            greedy_table = repo_cov[repo_cov.method == "greedy_coverage"][["k", "title", "score", "new_tags", "tags_covered", "coverage_pct"]]
            st.dataframe(
                greedy_table, use_container_width=True, hide_index=True,
                column_config={
                    "k": "Bước k", "title": f"{v['Entity']} hạt giống", "score": v["likes"],
                    "new_tags": f"{v['Tag']} mới", "tags_covered": f"Tổng {v['tag']} phủ", "coverage_pct": f"% toàn bộ {v['tag']}",
                },
            )
with tabs[5]:
    tl_bundle = load_temporal_link(base)
    lp_eval = tl_bundle["lp_eval"] if tl_bundle else pd.DataFrame()
    lp_top = tl_bundle["lp_top"] if tl_bundle else pd.DataFrame()
    if lp_top.empty and lp_eval.empty:
        st.info("Chưa có dữ liệu Dự đoán liên kết. Hãy chạy lại `python -m src.analyze --processed data/processed --out data/analysis`.")
    else:
        st.subheader(f"Dự đoán liên kết trên mạng {v['Tag']} (Link Prediction)")
        st.caption(
            f"Mô hình đồ thị: **Nút = {v['Tag']}**, **Cạnh = tập {v['Entity']} gắn chung 2 {v['tag']}**. "
            f"Kiểm định theo lát cắt thời gian `created_at`: dựng đồ thị huấn luyện từ các {v['entity']} cũ hơn mốc chia và chấm khả năng dự đoán các cạnh mới xuất hiện ở giai đoạn sau."
        )
        lp_labels = {
            "adamic_adar": "Adamic–Adar",
            "resource_allocation": "Resource Allocation",
            "jaccard": "Jaccard Coefficient",
            "common_neighbors": "Common Neighbors",
            "preferential_attachment": "Preferential Attachment",
        }
        lp_meta = summary.get("link_prediction") or {}
        if not lp_eval.empty:
            best_row = lp_eval.iloc[0]
            cutoff_y = int(best_row["cutoff_year"])
            best_label = lp_labels.get(best_row["method"], best_row["method"])
            m_lp1, m_lp2, m_lp3, m_lp4 = st.columns(4)
            m_lp1.metric("Mốc chia thời gian", f"≤ {cutoff_y} → > {cutoff_y}")
            m_lp2.metric("Cạnh mới thực tế", f"{int(best_row['positive_edges']):,}")
            m_lp3.metric("ROC-AUC tốt nhất", f"{best_row['roc_auc']:.4f}", delta=best_label, delta_color="off")
            m_lp4.metric("Precision@20 / @50", f"{best_row['precision_at_20']*100:.1f}% / {best_row['precision_at_50']*100:.1f}%")

            eval_view = lp_eval.copy()
            eval_view["Phương pháp"] = eval_view["method"].map(lp_labels).fillna(eval_view["method"])
            lp_chart1, lp_chart2 = st.columns(2)
            with lp_chart1:
                fig_auc = px.bar(
                    eval_view, x="Phương pháp", y="roc_auc", text_auto=".3f",
                    color="roc_auc", color_continuous_scale="Teal",
                    labels={"roc_auc": "ROC-AUC"},
                    title=f"ROC-AUC theo 5 độ đo (Train ≤ {cutoff_y}, Test > {cutoff_y})",
                )
                fig_auc.update_layout(coloraxis_showscale=False, xaxis_title="")
                fig_auc.update_yaxes(range=[0, 1.05])
                st.plotly_chart(fig_auc, use_container_width=True)
            with lp_chart2:
                prec_melted = eval_view.melt(
                    id_vars=["Phương pháp"], value_vars=["precision_at_20", "precision_at_50"],
                    var_name="Chỉ số", value_name="Tỷ lệ (%)",
                )
                prec_melted["Tỷ lệ (%)"] = prec_melted["Tỷ lệ (%)"] * 100.0
                prec_melted["Chỉ số"] = prec_melted["Chỉ số"].map({
                    "precision_at_20": "Precision@20", "precision_at_50": "Precision@50",
                })
                fig_prec = px.bar(
                    prec_melted, x="Phương pháp", y="Tỷ lệ (%)", color="Chỉ số", barmode="group",
                    text_auto=".1f", title="Độ chính xác Top-K (Precision@20 & @50)",
                )
                fig_prec.update_layout(xaxis_title="", legend=dict(orientation="h", y=-0.22))
                st.plotly_chart(fig_prec, use_container_width=True)

        if not lp_top.empty:
            st.subheader(f"Top cặp {v['Tag']} chưa nối được dự đoán sẽ kết nối")
            lp_c1, lp_c2, lp_c3 = st.columns([2, 2, 2], vertical_alignment="bottom")
            default_lp_method = lp_meta.get("best_method", "adamic_adar")
            lp_method_opts = [m for m in lp_labels if m in lp_top.columns]
            lp_method = lp_c1.selectbox(
                "Sắp xếp theo độ đo", lp_method_opts,
                index=lp_method_opts.index(default_lp_method) if default_lp_method in lp_method_opts else 0,
                format_func=lp_labels.get, key="lp_method_select",
            )
            only_cross = lp_c2.checkbox("Chỉ hiện cặp liên cộng đồng", value=False, key="lp_only_cross")
            n_draw = lp_c3.slider("Số cạnh dự đoán vẽ nét đứt", min_value=5, max_value=min(30, len(lp_top)), value=min(15, len(lp_top)), key="lp_draw_k")

            comm_lookup = ranking.set_index("topic").community.to_dict()
            pred_view = lp_top.copy()
            pred_view["community_a"] = pred_view["topic_a"].map(comm_lookup).fillna(pred_view["community_a"]).astype(int)
            pred_view["community_b"] = pred_view["topic_b"].map(comm_lookup).fillna(pred_view["community_b"]).astype(int)
            pred_view["cross_community"] = pred_view["community_a"] != pred_view["community_b"]
            if only_cross:
                pred_view = pred_view[pred_view["cross_community"]]
            pred_view = pred_view.sort_values([lp_method, "common_neighbors"], ascending=[False, False]).reset_index(drop=True)
            pred_view["rank"] = np.arange(1, len(pred_view) + 1)

            pred_cols = ["rank", "topic_a", "topic_b", "community_a", "community_b", "cross_community",
                         "jaccard", "resource_allocation", "common_neighbors"]
            if lp_method not in pred_cols:
                pred_cols.insert(6, lp_method)
            st.dataframe(
                pred_view[pred_cols],
                use_container_width=True, hide_index=True,
                column_config={
                    "rank": "Hạng", "topic_a": f"{v['Tag']} A", "topic_b": f"{v['Tag']} B",
                    "community_a": "CĐ A", "community_b": "CĐ B", "cross_community": "Liên CĐ",
                    "adamic_adar": st.column_config.NumberColumn("Adamic–Adar", format="%.3f"),
                    "resource_allocation": st.column_config.NumberColumn("Resource Alloc.", format="%.3f"),
                    "jaccard": st.column_config.NumberColumn("Jaccard", format="%.3f"),
                    "common_neighbors": "Hàng xóm chung",
                    "preferential_attachment": "Pref. Attach.",
                },
            )
            pred_edges = [
                (row.topic_a, row.topic_b, f"{lp_labels.get(lp_method, lp_method)}: {getattr(row, lp_method):.4g} · Hàng xóm chung: {int(row.common_neighbors)}")
                for row in pred_view.head(n_draw).itertuples(index=False)
            ]
            st.plotly_chart(
                graph_chart(G, ranking, max_nodes=min(85, len(G)), predicted_edges=pred_edges, entity_label=v["Entities"]),
                use_container_width=True,
            )
            st.caption(f"Đường nét đứt đỏ là các cặp {v['tag']} chưa có cạnh hiện tại nhưng đạt điểm dự đoán cao nhất (rê chuột vào giữa cạnh nét đứt để xem chi tiết).")
with tabs[6]:
    tl_bundle = load_temporal_link(base)
    temp_summary = tl_bundle["temp_summary"] if tl_bundle else pd.DataFrame()
    temp_topics = tl_bundle["temp_topics"] if tl_bundle else pd.DataFrame()
    if temp_summary.empty or temp_topics.empty:
        st.info("Chưa có dữ liệu Tiến hóa mạng theo thời gian. Hãy chạy lại `python -m src.analyze --processed data/processed --out data/analysis`.")
    else:
        st.subheader(f"Tiến hóa mạng {v['Tag']}–{v['Tag']} theo thời gian (Temporal SNA)")
        st.caption(
            f"Mỗi giai đoạn dựng một đồ thị riêng theo năm tạo {v['entity']} (`created_at`): **Nút = {v['Tag']}**, **Cạnh = tập {v['Entity']} chung trong giai đoạn đó**."
        )
        t_left, t_right = st.columns(2)
        with t_left:
            fig_t1 = go.Figure()
            fig_t1.add_trace(go.Bar(x=temp_summary["period"], y=temp_summary["question_count"], name=f"Số {v['entity']}", marker_color="#94a3b8", opacity=0.65))
            fig_t1.add_trace(go.Scatter(x=temp_summary["period"], y=temp_summary["edges"], name=f"Số cạnh {v['Tag']}–{v['Tag']}", mode="lines+markers", line={"width": 3, "color": "#2563eb"}))
            fig_t1.update_layout(title=f"Quy mô {v['entity']} và số cạnh qua các giai đoạn", barmode="overlay", legend=dict(orientation="h", y=-0.2))
            st.plotly_chart(fig_t1, use_container_width=True)
        with t_right:
            fig_t2 = go.Figure()
            fig_t2.add_trace(go.Scatter(x=temp_summary["period"], y=temp_summary["modularity"], name="Modularity (Louvain)", mode="lines+markers", line={"width": 3, "color": "#059669"}))
            fig_t2.add_trace(go.Scatter(x=temp_summary["period"], y=temp_summary["density"], name="Mật độ (Density)", mode="lines+markers", line={"width": 3, "color": "#d97706"}))
            fig_t2.update_layout(title="Cấu trúc cộng đồng (Modularity) và Mật độ mạng", legend=dict(orientation="h", y=-0.2))
            st.plotly_chart(fig_t2, use_container_width=True)

        st.dataframe(
            temp_summary[["period", "question_count", "nodes", "edges", "density", "average_clustering", "communities", "modularity"]],
            use_container_width=True, hide_index=True,
            column_config={
                "period": "Giai đoạn", "question_count": f"Số {v['entity']}", "nodes": f"Số {v['tag']}", "edges": "Số cạnh",
                "density": "Mật độ", "average_clustering": "Clustering TB", "communities": "Cộng đồng", "modularity": "Modularity",
            },
        )

        st.subheader(f"Quỹ đạo tiến hóa độ trung tâm của từng {v['Tag']}")
        all_temp_topics = sorted(temp_topics["topic"].unique().tolist())
        preferred_defaults = ["python", "javascript", "reactjs", "typescript", "docker", "c#", "node.js"]
        default_pick = [t for t in preferred_defaults if t in all_temp_topics]
        if not default_pick:
            default_pick = temp_topics.groupby("topic")["question_count"].sum().nlargest(6).index.tolist()
        tc1, tc2 = st.columns([3, 1])
        chosen_topics = tc1.multiselect(f"Chọn các {v['tag']} muốn theo dõi", all_temp_topics, default=default_pick, key="temp_topics_pick")
        temp_metric = tc2.selectbox(
            "Chỉ số theo dõi",
            ["degree", "question_count", "degree_centrality", "betweenness"],
            format_func={"degree": "Bậc (Degree)", "question_count": f"Số {v['entity']}", "degree_centrality": "Degree Centrality", "betweenness": "Betweenness"}.get,
            key="temp_metric_select",
        )
        if chosen_topics:
            period_order = temp_summary["period"].tolist()
            grid = pd.MultiIndex.from_product([period_order, chosen_topics], names=["period", "topic"]).to_frame(index=False)
            traj = grid.merge(temp_topics[["period", "topic", temp_metric]], on=["period", "topic"], how="left")
            traj[temp_metric] = traj[temp_metric].fillna(0)
            fig_traj = px.line(
                traj, x="period", y=temp_metric, color="topic", markers=True,
                category_orders={"period": period_order},
                labels={"period": "Giai đoạn", temp_metric: temp_metric, "topic": v["Tag"]},
                title=f"Tiến hóa {temp_metric} của các {v['tag']} qua thời gian (0 = chưa lọt top {v['tag']} giai đoạn đó)",
            )
            st.plotly_chart(fig_traj, use_container_width=True)

        st.subheader(f"Top {v['tag']} nổi bật trong từng giai đoạn")
        sel_period = st.selectbox("Chọn giai đoạn xem chi tiết", temp_summary["period"].tolist(), index=len(temp_summary) - 1, key="temp_period_select")
        period_slice = temp_topics[temp_topics["period"] == sel_period].sort_values(["degree", "question_count"], ascending=[False, False]).head(25)
        st.dataframe(
            period_slice[["topic", "question_count", "degree", "degree_centrality", "betweenness", "community"]],
            use_container_width=True, hide_index=True,
            column_config={
                "topic": v["Tag"], "question_count": f"Số {v['entity']}", "degree": "Bậc (Degree)",
                "degree_centrality": "Degree Centrality", "betweenness": "Betweenness", "community": "Cộng đồng",
            },
        )
with tabs[7]:
    available_names = sorted(filtered_repos.title.dropna().unique().tolist())
    selected_repo = st.selectbox(f"Chọn {v['entity']}", options=available_names)
    if selected_repo:
        st.caption(f"Gợi ý dựa trên Jaccard của tập {v['tag']}, không phải kết quả đánh giá {v['quality_note']}.")
        suggested = recommend(selected_repo, repos, edges)
        st.dataframe(suggested[["title", "jaccard", "shared_tags", "score", "url"]] if not suggested.empty else suggested,
                     use_container_width=True, hide_index=True,
                     column_config={"title": v["Entity"], "jaccard": "Jaccard", "shared_tags": f"{v['Tag']} chung",
                                    "score": v["likes"], "url": st.column_config.LinkColumn(v["platform"], display_text="Mở ↗")})
with tabs[8]:
    st.write("Nguồn:", source, "· Ngày tạo:", manifest.get("generated_at_utc"))
    st.json(manifest)
    st.dataframe(filtered_repos.head(300), use_container_width=True,
                 column_config={"title": v["Entity"], "primary_tag": v["category"], "score": v["likes"], "view_count": v["downloads"],
                                "url": st.column_config.LinkColumn(v["platform"], display_text="Mở ↗")})
    st.download_button(f"Tải danh sách {v['Entity']}–{v['Tag']} (CSV)", data=(Path(base) / "processed" / "question_tags.csv").read_bytes(), file_name="question_tags.csv", mime="text/csv")
