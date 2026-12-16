"use strict";

const svg = document.querySelector("#network");
const view = document.querySelector("#view");
const edgeLayer = document.querySelector("#edge-layer");
const edgeTooltip = document.querySelector("#edge-tooltip");
const routePath = document.querySelector("#route");
const nodeLayer = document.querySelector("#nodes");
const legend = document.querySelector("#legend");
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
const colors = [
  "#13766e", "#c2410c", "#6d28d9", "#b45309", "#1d4ed8", "#be185d", "#15803d", "#7c2d12",
  "#0284c7", "#4338ca", "#0f766e", "#a16207", "#dc2626", "#7e22ce", "#047857", "#334155",
];
const nodes = new Map();
let edges = [], order = [], revision, selected, gesture;
let zoom = 1, offsetX = 0, offsetY = 0, frame = 0, remaining = 0;
let originIds = [], mode = "all", visibleIds = new Set(), graphYears = [], graphMode = "repo_nodes", isHF = false, isSO = true;
let filters = {keyword: "", from: "", to: ""};
const get = id => document.getElementById(id);
const formats = new Intl.NumberFormat("vi-VN");

function send(type, payload = {}) {
  window.parent.postMessage({isStreamlitMessage: true, type, ...payload}, window.location.origin);
}

function element(tag, attributes = {}) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  return node;
}

function renderPositions() {
  for (const node of order) node.el.setAttribute("transform", `translate(${node.x} ${node.y})`);
  for (const edge of edges) {
    const visible = visibleIds.has(edge.a.id) && visibleIds.has(edge.b.id);
    edge.el.style.display = visible ? "" : "none";
    if (!visible) continue;
    edge.el.setAttribute("x1", edge.a.x);
    edge.el.setAttribute("y1", edge.a.y);
    edge.el.setAttribute("x2", edge.b.x);
    edge.el.setAttribute("y2", edge.b.y);
    const hit = Boolean(selected && (edge.a.id === selected || edge.b.id === selected));
    edge.el.classList.toggle("connected", hit);
    edge.el.classList.toggle("dim", Boolean(selected) && !hit);
  }
  const route = nodes.get(selected)?.path ?? [];
  routePath.setAttribute("d", route.length > 1 && route.every(id => visibleIds.has(id)) ? route.map((id, index) => {
    const node = nodes.get(id);
    return `${index ? "L" : "M"}${node.x},${node.y}`;
  }).join("") : "");
  svg.dataset.routeLength = String(route.length);
  deconflictLabels();
}

function deconflictLabels() {
  const placed = [];
  const scale = Math.max(zoom, 0.7);
  const rank = n => (n.el.classList.contains("active") ? 4 : 0) + (n.el.classList.contains("origin") ? 3 : 0)
    + (n.el.classList.contains("bridge") ? 2 : 0) + (n.el.classList.contains("major") ? 1 : 0);
  const candidates = order
    .filter(n => visibleIds.has(n.id) && !n.el.classList.contains("dim") &&
      (rank(n) > 0 || n.el.classList.contains("neighbor")))
    .sort((a, b) => rank(b) - rank(a) || b.stars - a.stars);
  for (const n of order) n.el.classList.remove("label-collided");
  for (const n of candidates) {
    const halfW = (Math.max(6, (n.labelText || "").length) * 6.8) / (2 * scale) + 6;
    const h = 16 / scale;
    const box = {x1: n.x - halfW, x2: n.x + halfW, y1: n.y - n.radius - 6 - h, y2: n.y - n.radius - 2};
    const hit = placed.some(p => !(box.x2 < p.x1 || box.x1 > p.x2 || box.y2 < p.y1 || box.y1 > p.y2));
    if (hit && !n.el.classList.contains("active") && !n.el.classList.contains("origin")) {
      n.el.classList.add("label-collided");
    } else {
      placed.push(box);
    }
  }
}

function tick() {
  frame = 0;
  // Weighted layout from Python provides anchors. Repulsion prevents markers
  // from overlapping while they settle or make room for a dragged node.
  for (const node of order) {
    node.vx += (node.anchorX - node.x) * 0.022;
    node.vy += (node.anchorY - node.y) * 0.022;
  }
  for (let i = 0; i < order.length; i++) {
    for (let j = i + 1; j < order.length; j++) {
      const a = order[i], b = order[j];
      const dx = b.x - a.x || 0.01, dy = b.y - a.y;
      const distance = Math.hypot(dx, dy), gap = a.radius + b.radius + 34;
      if (distance >= gap) continue;
      const force = (gap - distance) * 0.075;
      const fx = dx / distance * force, fy = dy / distance * force;
      a.vx -= fx; a.vy -= fy;
      b.vx += fx; b.vy += fy;
    }
  }
  for (const node of order) {
    if (node === gesture?.node) continue;
    node.vx *= 0.78; node.vy *= 0.78;
    node.x = Math.max(45, Math.min(955, node.x + node.vx));
    node.y = Math.max(60, Math.min(665, node.y + node.vy));
  }
  renderPositions();
  if (--remaining > 0) frame = requestAnimationFrame(tick);
  else fitToView();
}

function animate(steps) {
  if (reducedMotion.matches) {
    renderPositions();
    return;
  }
  remaining = Math.max(remaining, steps);
  if (!frame) frame = requestAnimationFrame(tick);
}

function updateView() {
  view.setAttribute("transform", `translate(${500 + offsetX} ${350 + offsetY}) scale(${zoom}) translate(-500 -350)`);
  deconflictLabels();
}

function fitToView() {
  const shown = order.filter(n => visibleIds.has(n.id));
  if (!shown.length) {
    zoom = 1;
    offsetX = offsetY = 0;
    updateView();
    return;
  }
  const pad = 28;
  const minX = Math.min(...shown.map(n => n.x - n.radius)) - pad;
  const maxX = Math.max(...shown.map(n => n.x + n.radius)) + pad;
  const minY = Math.min(...shown.map(n => n.y - n.radius - 16)) - pad;
  const maxY = Math.max(...shown.map(n => n.y + n.radius)) + pad;
  const spanX = Math.max(120, maxX - minX);
  const spanY = Math.max(120, maxY - minY);
  zoom = Math.max(0.75, Math.min(2.4, Math.min(1000 / spanX, 700 / spanY)));
  offsetX = (500 - (minX + maxX) / 2) * zoom;
  offsetY = (350 - (minY + maxY) / 2) * zoom;
  updateView();
}

function resetView() {
  fitToView();
}

function replay() {
  cancelAnimationFrame(frame);
  frame = remaining = 0;
  resetView();
  for (const node of order) {
    node.anchorX = node.targetX;
    node.anchorY = node.targetY;
    const scale = reducedMotion.matches ? 1 : 0.18;
    node.x = 500 + (node.targetX - 500) * scale;
    node.y = 350 + (node.targetY - 350) * scale;
    node.vx = node.vy = 0;
  }
  renderPositions();
  animate(105);
}

function setSelected(id) {
  if (!nodes.has(id)) return;
  selected = id;
  const neighborIds = new Set();
  for (const edge of edges) {
    if (!visibleIds.has(edge.a.id) || !visibleIds.has(edge.b.id)) continue;
    if (edge.a.id === id) neighborIds.add(edge.b.id);
    else if (edge.b.id === id) neighborIds.add(edge.a.id);
  }
  const hasNeighbors = neighborIds.size > 0;
  for (const node of order) {
    const active = node.id === id;
    const isNeighbor = neighborIds.has(node.id);
    node.el.classList.toggle("active", active);
    node.el.classList.toggle("neighbor", isNeighbor);
    node.el.classList.toggle("dim", hasNeighbors && !active && !isNeighbor);
    node.el.setAttribute("aria-pressed", String(active));
  }
  for (const row of document.querySelectorAll(".repo-row")) {
    row.setAttribute("aria-pressed", String(row.dataset.repoId === id));
  }
  renderDetail(nodes.get(id));
  renderPositions();
}

function textElement(tag, value) {
  const item = document.createElement(tag);
  item.textContent = value;
  return item;
}

function renderRepoCards(repos) {
  const list = document.createElement("ul");
  list.className = "neighbor-list";
  for (const r of repos) {
    const li = document.createElement("li");
    if (r.url && r.url.startsWith("https://github.com/")) {
      const a = textElement("a", r.name);
      a.href = r.url;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      a.style.fontWeight = "600";
      a.style.fontSize = "12px";
      li.append(a);
    } else {
      li.append(textElement("strong", r.name));
    }
    const meta = `${formats.format(r.stars)} sao · ${r.language || "Unknown"}`;
    li.append(textElement("small", meta));
    if (r.description) li.append(textElement("small", r.description.slice(0, 100)));
    list.append(li);
  }
  return list;
}

function renderEdgeDetail(edge) {
  const detail = get("detail");
  detail.replaceChildren(
    textElement("small", "Cạnh · Repository gắn chung 2 topic"),
    textElement("h2", `${edge.a.name} ↔ ${edge.b.name}`),
    textElement("p", `${formats.format(edge.sharedReposCount || 0)} repository chung · Jaccard ${(edge.weight * 100).toFixed(1)}%`),
  );
  if (edge.repositories?.length) {
    detail.append(textElement("small", `Top ${edge.repositories.length} repository tiêu biểu nối 2 topic:`));
    detail.append(renderRepoCards(edge.repositories));
  }
  const btnA = textElement("button", `Xem topic: ${edge.a.name}`);
  btnA.onclick = () => setSelected(edge.a.id);
  const btnB = textElement("button", `Xem topic: ${edge.b.name}`);
  btnB.style.marginLeft = "6px";
  btnB.onclick = () => setSelected(edge.b.id);
  detail.append(btnA, btnB);
}

function renderDetail(node) {
  const detail = get("detail");
  const origin = originIds.includes(node.id);
  if (graphMode === "topic_nodes_repo_edges") {
    detail.replaceChildren(
      textElement("small", origin ? "Topic trung tâm" : `Cộng đồng ${node.community}`),
      textElement("h2", node.name),
      textElement("p", `${formats.format(node.repo_count ?? node.stars)} repository hợp lệ`),
    );
    if (!origin) {
      detail.append(textElement("p", `Độ tương đồng Jaccard với tâm: ${(node.similarity * 100).toFixed(1)}%`));
    }
    const linked = edges
      .filter(edge => (edge.a.id === node.id || edge.b.id === node.id) && visibleIds.has(edge.a.id) && visibleIds.has(edge.b.id))
      .map(edge => ({other: edge.a.id === node.id ? edge.b : edge.a, edge}))
      .sort((x, y) => y.edge.weight - x.edge.weight)
      .slice(0, 6);
    if (linked.length) {
      detail.append(textElement("small", `Cạnh liên kết trực tiếp (${linked.length}) · bấm để xem repo chung:`));
      const list = document.createElement("ul");
      list.className = "neighbor-list";
      for (const item of linked) {
        const li = document.createElement("li");
        const btn = textElement("button", `${item.other.name} (${formats.format(item.edge.sharedReposCount || 0)} repo chung)`);
        btn.type = "button";
        btn.onclick = () => renderEdgeDetail(item.edge);
        const topNames = (item.edge.repositories || []).slice(0, 2).map(r => r.name).join(", ");
        li.append(btn, textElement("small", `Jaccard ${(item.edge.weight * 100).toFixed(1)}%${topNames ? " · " + topNames : ""}`));
        list.append(li);
      }
      detail.append(list);
    }
    if (node.top_repos?.length) {
      detail.append(textElement("small", `Repository tiêu biểu thuộc topic "${node.name}":`));
      detail.append(renderRepoCards(node.top_repos));
    }
    const recenter = textElement("button", "Dựng đồ thị từ topic này");
    recenter.disabled = node.id === originIds[0];
    recenter.onclick = () => send("streamlit:setComponentValue", {
      value: {id: node.id, revision}, dataType: "json",
    });
    detail.append(recenter);
    return;
  }
  const unit = isHF ? "likes" : (isSO ? "score" : "sao");
  const tagWord = (isHF || isSO) ? "tag" : "topic";
  const entityWord = isHF ? "model" : (isSO ? "câu hỏi" : "repo");
  const badge = textElement(
    "span",
    origin ? "◆ Điểm xuất phát" : (node.is_bridge ? `Cộng đồng ${node.community} · Cầu nối (Betweenness ${node.betweenness})` : `Cộng đồng ${node.community}`),
  );
  badge.className = "role-badge" + (origin ? " origin" : (node.is_bridge ? " bridge" : ""));
  detail.replaceChildren(
    badge,
    textElement("h2", node.name),
    textElement("p", `${node.language} · ${node.created_at || "Chưa có ngày tạo"}`),
    textElement("p", `${formats.format(node.stars)} ${unit}`),
  );
  if (!origin) {
    detail.append(textElement("p", `Tương đồng trung bình ${(node.similarity * 100).toFixed(1)}%`));
    if (node.path.length > 1 && node.path.every(id => visibleIds.has(id))) {
      detail.append(textElement("small", [...node.path].reverse().map(id => nodes.get(id).name).join(" → ")));
    }
  }
  if (node.description) {
    detail.append(textElement("p", node.description));
  } else if (!isHF) {
    detail.append(textElement("p", "Chưa có mô tả."));
  }
  detail.append(textElement("p", node.topics.join(" · ")));
  const linked = edges
    .filter(edge => (edge.a.id === node.id || edge.b.id === node.id) && visibleIds.has(edge.a.id) && visibleIds.has(edge.b.id))
    .map(edge => ({other: edge.a.id === node.id ? edge.b : edge.a, weight: edge.weight, shared: edge.shared}))
    .sort((x, y) => y.weight - x.weight)
    .slice(0, 6);
  if (linked.length) {
    detail.append(textElement("small", `Liên kết trực tiếp (${linked.length}) · theo ${tagWord} chung:`));
    const list = document.createElement("ul");
    list.className = "neighbor-list";
    for (const item of linked) {
      const li = document.createElement("li");
      const btn = textElement("button", item.other.name);
      btn.type = "button";
      btn.onclick = () => setSelected(item.other.id);
      const sharedText = item.shared.length ? item.shared.join(", ") : `${tagWord} chung`;
      li.append(btn, textElement("small", `Tương đồng ${(item.weight * 100).toFixed(1)}% · chung: ${sharedText}`));
      list.append(li);
    }
    detail.append(list);
  }
  if (node.url && (node.url.startsWith("https://stackoverflow.com/") || node.url.startsWith("https://huggingface.co/") || node.url.startsWith("https://github.com/"))) {
    const linkLabel = node.url.startsWith("https://stackoverflow.com/")
      ? "Mở trên Stack Overflow ↗"
      : (node.url.startsWith("https://huggingface.co/") ? "Mở trên Hugging Face ↗" : "Mở trên GitHub ↗");
    const link = textElement("a", linkLabel);
    link.href = node.url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    detail.append(link, document.createElement("br"));
  }
  const recenter = textElement("button", `Dựng đồ thị từ ${entityWord} này`);
  recenter.disabled = node.id === originIds[0];
  recenter.onclick = () => send("streamlit:setComponentValue", {
    value: {id: node.id, revision}, dataType: "json",
  });
  detail.append(recenter);
}

function repoRow(node, metadata) {
  const button = textElement("button", node.name);
  button.className = "repo-row";
  button.dataset.repoId = node.id;
  if (metadata) button.append(textElement("small", metadata));
  button.onclick = () => setSelected(node.id);
  return button;
}

function renderWorkspace() {
  const originDate = nodes.get(originIds[0]).created_at;
  const matches = order.filter(node => {
    if (originIds.includes(node.id)) return mode === "all" || mode === "table";
    if (mode === "older" || mode === "newer") {
      if (!node.created_at || !originDate || (mode === "older"
        ? node.created_at >= originDate : node.created_at <= originDate)) return false;
    }
    const year = node.created_at?.slice(0, 4);
    if (filters.from && (!year || year < filters.from)) return false;
    if (filters.to && (!year || year > filters.to)) return false;
    const searchable = [node.name, node.language, ...node.topics].join(" ").toLowerCase();
    return searchable.includes(filters.keyword);
  });
  const mapMode = mode === "all";
  document.querySelector(".map").hidden = !mapMode;
  get("table-view").hidden = mapMode;
  for (const id of ["all", "older", "newer", "table"]) get(id).setAttribute("aria-pressed", String(id === mode));
  visibleIds = new Set(matches.map(node => node.id));
  for (const node of order) node.el.style.display = visibleIds.has(node.id) ? "" : "none";
  get("result-count").textContent = graphMode === "topic_nodes_repo_edges"
    ? `${matches.length}/${order.length} tag`
    : `${matches.length}/${order.length} ${isHF ? "model" : (isSO ? "câu hỏi" : "repository")}`;
  get("results").replaceChildren(...matches.map(node => repoRow(node,
    graphMode === "topic_nodes_repo_edges"
      ? (originIds.includes(node.id) ? `Topic tâm · ${formats.format(node.repo_count ?? node.stars)} repo` : `${formats.format(node.repo_count ?? node.stars)} repo · Cộng đồng ${node.community}`)
      : (originIds.includes(node.id) ? "Điểm xuất phát" : `${node.language} · ${node.created_at?.slice(0, 4) || "—"}`))));
  const rows = matches.map(node => {
    const row = document.createElement("tr");
    const name = document.createElement("td");
    name.append(repoRow(node));
    const cols = graphMode === "topic_nodes_repo_edges"
      ? [
          `Cộng đồng ${node.community}`,
          formats.format(node.repo_count ?? node.stars),
          originIds.includes(node.id) ? "Topic tâm" : `${(node.similarity * 100).toFixed(1)}%`,
        ]
      : [
          node.created_at?.slice(0, 4) || "—",
          formats.format(node.stars),
          originIds.includes(node.id) ? "Điểm xuất phát" : `${(node.similarity * 100).toFixed(1)}%`,
        ];
    row.append(name, ...cols.map(value => textElement("td", value)));
    return row;
  });
  if (!matches.length) {
    const row = document.createElement("tr");
    const cell = textElement("td", `Không có ${isHF ? "model" : "repo"} phù hợp.`);
    cell.colSpan = 4;
    row.append(cell);
    rows.push(row);
  }
  get("table-body").replaceChildren(...rows);
  if (matches.length) setSelected(visibleIds.has(selected) ? selected : matches[0].id);
  else {
    get("detail").replaceChildren(textElement("p", `Không có ${isHF ? "model" : "repo"} phù hợp với chế độ xem.`));
    renderPositions();
  }
}

function renderColors() {
  const byYear = get("color-mode").value === "year";
  const low = Number(graphYears[0]), high = Number(graphYears.at(-1));
  const entries = new Map();
  for (const node of order) {
    const year = node.created_at?.slice(0, 4);
    const fraction = high > low ? (Number(year) - low) / (high - low) : 0.5;
    const shade = year ? `hsl(176 43% ${76 - fraction * 48}%)` : "#849394";
    node.el.querySelector(".marker").setAttribute("fill", byYear ? shade : node.color);
    if (byYear) entries.set(year || "Chưa rõ năm", shade);
    else entries.set(`Cộng đồng ${node.community}`, node.color);
  }
  legend.replaceChildren(...[...entries].sort(([a], [b]) => a.localeCompare(b, "vi", {numeric: true}))
    .map(([label, color]) => {
      const item = textElement("span", label);
      const dot = document.createElement("i");
      dot.style.background = color;
      item.prepend(dot);
      return item;
    }));
}

function build(graph) {
  gesture = null;
  svg.classList.remove("moving");
  graphMode = graph.graph_mode || "repo_nodes";
  isHF = graph.source === "huggingface_api";
  isSO = graph.source !== "huggingface_api" && graph.source !== "github_api";
  const topicMode = graphMode === "topic_nodes_repo_edges";
  get("older").textContent = isHF ? "Model cũ hơn" : (isSO ? "Câu hỏi cũ hơn" : "Repo cũ hơn");
  get("newer").textContent = isHF ? "Model mới hơn" : (isSO ? "Câu hỏi mới hơn" : "Repo mới hơn");
  get("keyword").placeholder = isHF ? "Tìm model hoặc tag" : (isSO ? "Tìm câu hỏi hoặc tag" : "Tìm repo hoặc topic");
  get("older").hidden = topicMode;
  get("newer").hidden = topicMode;
  get("year-from-wrap").hidden = topicMode;
  get("year-to-wrap").hidden = topicMode;
  if (topicMode) get("color-mode").value = "community";
  get("color-mode").parentElement.hidden = topicMode;
  get("table-head").replaceChildren(
    ...(topicMode
      ? ["Tag", "Cộng đồng", "Số câu hỏi", "Tương đồng"]
      : (isHF ? ["Model", "Năm", "Likes", "Tương đồng"] : (isSO ? ["Câu hỏi", "Năm", "Score", "Tương đồng"] : ["Repository", "Năm", "Sao", "Tương đồng"])))
      .map(text => textElement("th", text))
  );
  get("how-to-read").textContent = topicMode
    ? "Mỗi nút là một tag (kích thước theo số lượng câu hỏi, hình thoi là tag tâm). Cạnh đại diện cho tập các câu hỏi gắn chung 2 tag (lọc thưa k-NN top 5, trọng số Jaccard)."
    : (isHF
      ? "Mỗi nút là một model (kích thước theo số likes, hình thoi là điểm xuất phát, viền cam nét đứt là model cầu nối Betweenness). Cạnh nối các model dùng chung tag (IDF-Cosine / Jaccard, xương sống MST + k-NN)."
      : (isSO
        ? "Mỗi nút là một câu hỏi Stack Overflow (kích thước theo score, hình thoi là điểm xuất phát, viền cam nét đứt là câu hỏi cầu nối Betweenness). Cạnh nối các câu hỏi dùng chung tag (IDF-Cosine / Jaccard, xương sống MST + k-NN)."
        : "Mỗi nút là một repo (kích thước theo số sao, hình thoi là điểm xuất phát, viền cam nét đứt là repo cầu nối Betweenness). Cạnh nối các repo dùng chung topic (IDF-Cosine / Jaccard, xương sống MST + k-NN)."));
  nodes.clear();
  edgeLayer.replaceChildren();
  nodeLayer.replaceChildren();
  legend.replaceChildren();
  const groups = [...new Set(graph.nodes.map(node => node.community))].sort((a, b) => a - b);
  const palette = new Map(groups.map((id, index) => [id, colors[index % colors.length]]));
  const origins = new Set(graph.origins);
  const majorIds = new Set(
    [...graph.nodes].sort((a, b) => b.stars - a.stars).slice(0, 6).map(n => n.id)
  );
  const shortNodeLabel = name => {
    const clean = String(name || "").replace(/&nbsp;|\u00a0/g, " ").trim();
    if (!isSO) {
      const tail = clean.split("/").pop();
      return tail.length > 22 ? tail.slice(0, 21) + "…" : tail;
    }
    const stripped = clean
      .replace(/^(how (do i|to|can i)|why (does|is|do|am i)|what (is|does|are)|is it possible to|error:\s*|fixing\s+|solving\s+)/i, "")
      .replace(/^["'`\s]+/, "")
      .trim() || clean;
    return stripped.length > 20 ? stripped.slice(0, 19) + "…" : stripped;
  };
  order = graph.nodes.map(raw => {
    const origin = origins.has(raw.id);
    const radius = 7 + 2.1 * Math.log10(1 + raw.stars) + (origin ? 3 : 0);
    const cls = ["node", origin ? "origin" : "", raw.is_bridge ? "bridge" : "", majorIds.has(raw.id) ? "major" : ""].filter(Boolean).join(" ");
    const g = element("g", {
      class: cls, tabindex: "0", role: "button",
      "aria-label": raw.name, "data-repo-id": raw.id,
    });
    const marker = origin
      ? element("path", {d: `M0,-${radius}L${radius},0L0,${radius}L-${radius},0Z`})
      : element("circle", {r: radius});
    marker.setAttribute("class", "marker");
    marker.setAttribute("fill", palette.get(raw.community));
    const hit = element("circle", {r: radius + 7, fill: "transparent"});
    const tooltip = element("title");
    tooltip.textContent = topicMode
      ? `${raw.name} · ${formats.format(raw.repo_count ?? raw.stars)} câu hỏi`
      : `${raw.name} · ${raw.stars.toLocaleString("vi-VN")} ${isHF ? "likes" : (isSO ? "score" : "sao")}`;
    const labelText = shortNodeLabel(raw.name);
    const label = element("text", {class: "label", y: -radius - 6});
    label.textContent = labelText;
    g.append(tooltip, hit, marker, label);
    g.addEventListener("keydown", event => {
      if (event.key !== "Enter" && event.key !== " ") return;
      event.preventDefault();
      setSelected(raw.id);
    });
    nodeLayer.append(g);
    const node = {...raw, el: g, radius, labelText, color: palette.get(raw.community),
                  targetX: 40 + raw.x * 0.92, targetY: 55 + raw.y * 0.84};
    nodes.set(raw.id, node);
    return node;
  });
  const maxWeight = Math.max(...graph.edges.map(edge => edge.weight), 0.01);
  const mapBox = document.querySelector(".map");
  function showEdgeTip(event, text) {
    const rect = mapBox.getBoundingClientRect();
    edgeTooltip.textContent = text;
    edgeTooltip.hidden = false;
    const x = Math.min(rect.width - edgeTooltip.offsetWidth - 8, Math.max(8, event.clientX - rect.left + 12));
    const y = Math.min(rect.height - edgeTooltip.offsetHeight - 8, Math.max(8, event.clientY - rect.top + 12));
    edgeTooltip.style.left = `${x}px`;
    edgeTooltip.style.top = `${y}px`;
  }
  edgeTooltip.hidden = true;
  edges = graph.edges.map(raw => {
    const a = nodes.get(raw.source), b = nodes.get(raw.target);
    const shared = Array.isArray(raw.shared_topics) ? raw.shared_topics : [];
    const repos = Array.isArray(raw.repositories) ? raw.repositories : [];
    const repoCount = Number(raw.shared_repos_count || 0);
    const width = (1 + 2.2 * (raw.weight / maxWeight)).toFixed(2);
    const simLabel = graph.similarity_mode === "jaccard" ? "Jaccard" : "IDF-Cosine";
    const label = graphMode === "topic_nodes_repo_edges"
      ? `${a.name} ↔ ${b.name}\n${formats.format(repoCount)} repository chung · Jaccard ${(raw.weight * 100).toFixed(1)}%${repos.length ? "\nTiêu biểu: " + repos.slice(0, 3).map(r => r.name).join(", ") : ""}`
      : `${a.name} ↔ ${b.name}\n${simLabel} ${(raw.weight * 100).toFixed(1)}%${raw.is_mst ? " · MST" : ""} · chung (${shared.length}): ${shared.join(", ") || "topic chung"}`;
    const line = element("line", {class: "edge", "stroke-width": width, "aria-label": label});
    const edgeObj = {a, b, weight: raw.weight, shared, sharedReposCount: repoCount, repositories: repos, el: line};
    line.addEventListener("pointerenter", event => showEdgeTip(event, label));
    line.addEventListener("pointermove", event => showEdgeTip(event, label));
    line.addEventListener("pointerleave", () => { edgeTooltip.hidden = true; });
    if (graphMode === "topic_nodes_repo_edges") {
      line.addEventListener("click", () => renderEdgeDetail(edgeObj));
    }
    edgeLayer.append(line);
    return edgeObj;
  });
  originIds = graph.origins;
  get("share-link").hidden = true;
  get("copy-link").textContent = "Sao chép liên kết";
  selected = originIds[0];
  mode = "all";
  get("origin-name").textContent = originIds.map(id => nodes.get(id).name).join(" + ");
  graphYears = [...new Set(order.flatMap(node => node.created_at ? [node.created_at.slice(0, 4)] : []))].sort();
  for (const id of ["year-from", "year-to"]) {
    get(id).replaceChildren(new Option("Bất kỳ", ""), ...graphYears.map(year => new Option(year, year)));
  }
  filters = {keyword: "", from: "", to: ""};
  get("keyword").value = "";
  replay();
  renderWorkspace();
  renderColors();
}

function position(event) {
  return new DOMPoint(event.clientX, event.clientY).matrixTransform(svg.getScreenCTM().inverse());
}

svg.addEventListener("pointerdown", event => {
  if (gesture || event.button !== 0) return;
  const hit = event.target.closest(".node");
  const node = hit ? nodes.get(hit.dataset.repoId) : null;
  const point = position(event);
  gesture = {id: event.pointerId, point, x: event.clientX, y: event.clientY,
             node, fromX: node ? node.x : offsetX, fromY: node ? node.y : offsetY, moved: false};
  svg.setPointerCapture(event.pointerId);
});
svg.addEventListener("pointermove", event => {
  if (gesture?.id !== event.pointerId) return;
  if (!gesture.moved && Math.hypot(event.clientX - gesture.x, event.clientY - gesture.y) < 4) return;
  gesture.moved = true;
  svg.classList.add("moving");
  const point = position(event);
  const dx = point.x - gesture.point.x, dy = point.y - gesture.point.y;
  const {node, fromX, fromY} = gesture;
  if (node) {
    node.x = node.anchorX = Math.max(35, Math.min(965, fromX + dx / zoom));
    node.y = node.anchorY = Math.max(75, Math.min(660, fromY + dy / zoom));
    node.vx = node.vy = 0;
    renderPositions();
    animate(22);
  } else {
    offsetX = fromX + dx; offsetY = fromY + dy;
    updateView();
  }
});
function endGesture(event) {
  if (gesture?.id !== event.pointerId) return;
  const {node, moved} = gesture;
  gesture = null;
  svg.classList.remove("moving");
  if (event.type === "pointerup" && node && !moved) setSelected(node.id);
}
svg.addEventListener("pointerup", endGesture);
svg.addEventListener("pointercancel", endGesture);
svg.addEventListener("lostpointercapture", endGesture);
document.querySelector("#zoom-in").onclick = () => { zoom = Math.min(3, zoom * 1.25); updateView(); };
document.querySelector("#zoom-out").onclick = () => { zoom = Math.max(0.55, zoom / 1.25); updateView(); };
document.querySelector("#reset").onclick = resetView;
document.querySelector("#replay").onclick = replay;
for (const id of ["all", "older", "newer", "table"]) {
  get(id).onclick = () => { mode = id; if (order.length) renderWorkspace(); };
}
get("filter-toggle").onclick = () => {
  const panel = get("filters");
  panel.hidden = !panel.hidden;
  get("filter-toggle").setAttribute("aria-expanded", String(!panel.hidden));
};
get("filters").addEventListener("submit", event => {
  event.preventDefault();
  const from = get("year-from").value, to = get("year-to").value;
  if (from && to && from > to) {
    get("year-to").setCustomValidity("Năm kết thúc phải từ năm bắt đầu trở đi.");
    get("year-to").reportValidity();
    get("year-to").setCustomValidity("");
    return;
  }
  filters = {keyword: get("keyword").value.trim().toLowerCase(), from, to};
  if (order.length) renderWorkspace();
});
get("filters").addEventListener("reset", () => {
  filters = {keyword: "", from: "", to: ""};
  if (order.length) renderWorkspace();
});
get("color-mode").addEventListener("change", renderColors);
get("copy-link").onclick = async () => {
  if (!originIds.length) return;
  const base = new URLSearchParams(location.search).get("streamlitUrl");
  const url = new URL(base || "/", location.origin);
  if (url.origin !== location.origin) return;
  url.searchParams.delete("origin");
  url.searchParams.delete("topic");
  if (graphMode === "topic_nodes_repo_edges") {
    url.searchParams.set("topic", originIds[0]);
  } else {
    for (const id of originIds) url.searchParams.append("origin", id);
  }
  const button = get("copy-link");
  get("share-link").hidden = false;
  const input = get("share-url");
  input.value = url.href;
  input.focus();
  input.select();
  try {
    await navigator.clipboard.writeText(url.href);
    button.textContent = "Đã sao chép";
  } catch {
    button.textContent = "Liên kết sẵn để sao chép";
  }
};
reducedMotion.addEventListener("change", () => { if (reducedMotion.matches && order.length) replay(); });

window.addEventListener("message", event => {
  if (event.source !== window.parent || event.origin !== window.location.origin ||
      event.data?.type !== "streamlit:render") return;
  const {graph, revision: next} = event.data.args;
  if (revision !== next) {
    revision = next;
    build(graph);
  }
});
new ResizeObserver(() => send("streamlit:setFrameHeight", {height: Math.ceil(document.body.getBoundingClientRect().height)}))
  .observe(document.body);
send("streamlit:componentReady", {apiVersion: 1});
