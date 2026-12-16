# Báo cáo SNA — Stack Overflow Question–Tag

## Tên đề tài
**Phân tích cấu trúc mạng thẻ công nghệ, phát hiện cộng đồng và tối ưu hóa ảnh hưởng trên hệ sinh thái câu hỏi lập trình Stack Overflow**.

---

## 1. Mở đầu & Mục tiêu nghiên cứu
- **Bối cảnh:** Stack Overflow là diễn đàn hỏi–đáp lập trình lớn nhất thế giới; mỗi câu hỏi (*question*) được gắn từ 1 đến 5 thẻ công nghệ (*tags*) chuẩn hóa phản ánh ngôn ngữ, framework, công cụ và bài toán kỹ thuật (như `python`, `reactjs`, `javascript`, `c#`, `.net`, `docker`, `pytorch`). Mạng liên kết giữa câu hỏi và tag phản ánh trực tiếp cấu trúc phân cụm và sự tiến hóa của hệ sinh thái công nghệ phần mềm.
- **Câu hỏi nghiên cứu:**
  - **RQ1:** Những tag công nghệ nào đóng vai trò trung tâm và cầu nối theo các độ đo SNA?
  - **RQ2:** Có thể phát hiện các cộng đồng hệ sinh thái công nghệ rõ rệt từ mạng đồng xuất hiện tag không?
  - **RQ3:** Khi áp dụng **Tối ưu hóa ảnh hưởng mạng xã hội (Influence Maximization)**, mô hình đề xuất **CELF (IC/LT)** và **Greedy Maximum Coverage** có vượt trội hơn các baseline cục bộ về độ lan tỏa, độ phủ cộng đồng và chi phí tính toán không?
  - **RQ4:** Các độ đo cấu trúc cục bộ (**Link Prediction**) có dự đoán chính xác các cặp tag mới kết nối theo thời gian không, và cấu trúc cộng đồng Stack Overflow biến đổi như thế nào qua giai đoạn 2019–2026 (**Temporal SNA**)?
  - **RQ5:** Có thể tích hợp khám phá trực quan mạng Question–Question và xếp hạng câu hỏi liên quan vào một ứng dụng web tương tác không?

---

## 2. Nguồn thu thập dữ liệu & Dấu thời gian truy cập (Last Access)

### 2.1. Nguồn dữ liệu và phương pháp thu thập
- **Nguồn chính:** Stack Exchange REST API v2.3 công khai — endpoint `GET https://api.stackexchange.com/2.3/questions` (`site=stackoverflow`), lưu trữ cục bộ tại `data/stackoverflow.db` (`source = stackoverflow_api`) bằng script [`src/crawl_so.py`](src/crawl_so.py).
- **Chiến lược lấy mẫu (`data/processed/manifest.json`):** Sắp xếp giảm dần theo điểm bình chọn (`sort=votes&order=desc&min=5`), kích thước trang `pagesize = 100`, cắt lát theo **11 cửa sổ thời gian liên tục từ `2019` đến `2026`** (`2019`, `2020-H1`, `2020-H2`, `2021-H1`, `2021-H2`, `2022-H1`, `2022-H2`, `2023-H1`, `2023-H2`, `2024`, `2025-2026`, tối đa 25 trang/lát cắt). Thu thập **26.000 câu hỏi thô** trong hạn mức miễn phí (260/300 request).
- **Dấu thời gian truy cập (Last Access):**
  - **Last access Stack Exchange API (thu thập dữ liệu thô vào `data/stackoverflow.db`):** `2026-12-07T14:01:59Z` (`21:01:59 GMT+7 ngày 07/12/2026`).
  - **Lần chạy tiền xử lý gần nhất (`data/processed/manifest.json`):** `2026-12-07T14:02:21Z` (`21:02:21 GMT+7 ngày 07/12/2026`).
  - **Lần chạy phân tích SNA, IM, Link Prediction & Temporal gần nhất (`data/analysis/summary.json`):** `2026-12-07T14:02:46Z` (`21:02:46 GMT+7 ngày 07/12/2026`).
  - **Last access tài liệu tham khảo & cập nhật báo cáo:** `2026-12-16`.

### 2.2. Phương pháp làm sạch dữ liệu (`src/prepare.py`)
1. **Khử trùng lặp & chuẩn hóa định dạng tag:** loại trùng `question_id`, chuyển chữ thường, giải mã HTML entities cho tiêu đề (`html.unescape`), chỉ giữ tag khớp regex `^[a-z0-9.][a-z0-9.+#-]{0,49}$` — qua đó **bảo toàn các tag công nghệ đặc thù của Stack Overflow** như `c#`, `c++`, `.net`, `asp.net-core`, `node.js`, `vue.js`, `python`, `r`, `c`, `go`.
2. **Lọc chất lượng câu hỏi:** loại câu hỏi không có tag hợp lệ và áp ngưỡng **`score ≥ 5`** (`MIN_SCORE = 5`), **`view_count ≥ 500`** (`MIN_VIEWS = 500`). Không loại tag `python`.

| Chỉ tiêu | Giá trị |
|---|---:|
| Câu hỏi thô thu thập (`raw_questions.csv`) | **26.000** |
| Loại do trùng `question_id` (`duplicate_question_id`) | 0 |
| Loại do không có tag hợp lệ (`no_valid_tags`) | 0 |
| Loại do `score < 5` (`below_min_score`) | 0 |
| Loại do `view_count < 500` (`below_min_views`) | 838 |
| **Câu hỏi sạch (`questions.csv`)** | **25.162** (`minimum_20000_questions_met = true`) |
| **Số tag công nghệ duy nhất** | **7.834** |
| **Liên kết Question–Tag (`question_tags.csv`)** | **80.122** |

### 2.3. Mô tả thuộc tính của tập dữ liệu (Data Dictionary)

1. **Bảng thuộc tính Câu hỏi (`questions` trong `data/stackoverflow.db` và `data/processed/questions.csv` — 25.162 dòng × 15 cột):**

| Thuộc tính | Kiểu dữ liệu | Nguồn từ Stack Exchange API v2.3 & Vai trò trong bài toán SNA |
|---|---|---|
| `question_id` | `INTEGER` (Primary Key) | Mã định danh số nguyên duy nhất của câu hỏi trên Stack Overflow. |
| `title` | `TEXT` | Tiêu đề câu hỏi (đã `html.unescape`), hiển thị trên dashboard, đồ thị và bảng xếp hạng. |
| `url` | `TEXT` | Đường dẫn công khai `https://stackoverflow.com/questions/<question_id>`. |
| `body_excerpt` | `TEXT` | Tóm tắt trạng thái phản hồi (`Answers: <n> · Answered/Unanswered`). |
| `primary_tag` | `TEXT` | Tag chính đầu tiên của câu hỏi (fallback `"Unknown"`), dùng cho bộ lọc theo hệ sinh thái. |
| `score` | `INTEGER` | Điểm bình chọn (upvotes − downvotes); dùng lọc ngưỡng `≥ 5`, kích thước nút Question–Question và tiêu chí $\log(1+\text{score})$ trong TOPSIS. |
| `view_count` | `INTEGER` | Tổng lượt xem câu hỏi; dùng lọc ngưỡng `≥ 500` và tiêu chí $\log(1+\text{view\_count})$ trong TOPSIS. |
| `answer_count` | `INTEGER` | Số câu trả lời hiện có của câu hỏi. |
| `is_answered` | `INTEGER` (`0`/`1`) | Cờ đánh dấu câu hỏi đã có câu trả lời được chấp nhận/có điểm dương hay chưa. |
| `created_at` | `TEXT` (ISO 8601 UTC) | Thời điểm đăng câu hỏi (`creation_date`); dùng chia lát cắt **Link Prediction** (`≤ 2023` vs `2024–2026`) và 4 snapshot **Temporal SNA** (`2019–2026`). |
| `updated_at` | `TEXT` (ISO 8601 UTC) | Thời điểm hoạt động gần nhất (`last_activity_date`). |
| `tags_json` / `tags` | `TEXT` | Trong `stackoverflow.db` là mảng JSON `tags` gốc; sau `src/prepare.py` chuyển thành chuỗi `tags` phân tách bởi `;` đã chuẩn hóa. |
| `tag_count` | `INTEGER` | Số tag công nghệ hợp lệ của câu hỏi (1–5 tag). |
| `search_slice` | `TEXT` | Lát cắt thời gian khi cào (ví dụ `2021-H1`, `2024`). |
| `collected_at` | `TEXT` (ISO 8601 UTC) | Dấu thời gian crawler ghi bản ghi vào SQLite (`2026-12-07`). |

2. **Bảng cạnh mạng hai phía (`data/processed/question_tags.csv` — 80.122 dòng) & Tần suất tag (`tag_frequency.csv` — 7.834 dòng):**
   - `question_tags.csv`: gồm 3 cột `question_id`, `title`, `tag` — mỗi dòng là một cạnh `question → tag` trong mạng hai phía gốc.
   - `tag_frequency.csv`: gồm 2 cột `tag` và `question_count` (số câu hỏi duy nhất gắn tag đó).

---

## 3. Đề xuất phương pháp & Mô hình đề xuất

### 3.1. Biểu diễn đồ thị — Mạng gốc hai phía & 2 phép chiếu đối ngẫu (Định nghĩa rõ Nút và Cạnh)

Toàn bộ dự án xuất phát từ **1 mạng gốc hai phía Question–Tag** và sử dụng **2 phép chiếu đối ngẫu (*dual one-mode projections*)**:

| Đồ thị | Dùng cho bài toán | Nút (Node) là gì | Cạnh (Edge) & Trọng số là gì | Quy mô trên dữ liệu thật |
|---|---|---|---|---|
| **1. Mạng gốc hai phía Question–Tag** $B = (Q, T, E)$ | HITS (tab *Độ trung tâm*), Personalized PageRank (tab *Xếp hạng & Đánh giá*), Question Maximum Coverage (mục 2 tab *Ảnh hưởng*), kiến trúc **Attr-BiModGNN v2** | **2 loại nút:** tập Câu hỏi $Q$ **và** tập Tag $T$ | **Cạnh có hướng** `question → tag` (cho HITS) hoặc **vô hướng** `question ↔ tag` (cho PPR, Coverage, BiModGNN) biểu thị câu hỏi gắn tag công nghệ tương ứng | **25.162** nút Câu hỏi + **7.834** nút Tag; **80.122** cạnh |
| **2. Phép chiếu Tag–Tag (đồ thị SNA chính)** $G = (T', E')$ | Toàn bộ chế độ **Phân tích mạng Tag** (*Tổng quan*, *Đồ thị tag*, *Độ trung tâm*, *Cộng đồng* 4 thuật toán, Gephi `.gexf`, **Tối ưu ảnh hưởng IC/LT**, **Dự đoán liên kết**, **Tiến hóa thời gian 2019–2026**) | **Tag công nghệ** (`250` tag phổ biến nhất có `≥ 12` câu hỏi) | **Cạnh đại diện cho tập các Câu hỏi gắn chung 2 tag** (`≥ 3` câu hỏi chung và `Jaccard ≥ 0,015`), trọng số $w(u,v) = \text{Jaccard}(Q_u, Q_v)$. Khi chạy **IC/LT** chuyển sang cạnh có hướng Weighted Cascade $p(u \to v) = \frac{w(u,v)}{\sum_{x \in N(v)} w(x,v)}$ | **250** nút Tag, **765** cạnh vô hướng |
| **3. Phép chiếu đối ngẫu Question–Question (khám phá cục bộ)** $G_{\text{ego}}$ | Riêng tab **Khám phá câu hỏi** tương tác (`graph_by_query` / `graph`) | **Câu hỏi** (`10`–`80` câu hỏi quanh tag/từ khóa hoặc câu hỏi tâm, kích thước theo `score`; viền cam nét đứt = Top 3 **câu hỏi cầu nối Betweenness**) | **Cạnh đại diện cho tập Tag gắn chung giữa 2 câu hỏi** (trọng số **IDF / Adamic–Adar Cosine** hoặc Jaccard, lọc xương sống **MST Kruskal + k-NN top 5**, mở rộng đa bước **Personalized PageRank**, đường đi ngắn nhất **Dijkstra**) | Đồ thị con cục bộ `10`–`80` nút Câu hỏi theo truy vấn |

- **Không dùng đồ thị hỗn hợp (*Mixed Graph*):** mỗi bài toán sử dụng một cấu trúc đồ thị thuần nhất (hai phía có hướng cho HITS, hai phía vô hướng cho PPR/Coverage/BiModGNN, đơn vô hướng có trọng số cho Tag–Tag/Question–Question, và đơn có hướng có trọng số xác suất riêng cho IC/LT).

#### 3.1.1. Quy ước gán nhãn ID ↔ Tên nút (Node ID–Label Mapping)
Mỗi thực thể được gắn **ID số/mã ngắn** ánh xạ 1–1 sang **nhãn tên thật** (trích mẫu 5 câu hỏi & 5 tag thật từ `data/processed/questions.csv` và `topic_communities_leiden.csv`):

| Mã nút | `question_id` (Stack Overflow) | Tiêu đề Câu hỏi (`title`) | Score | Lượt xem | Tập tag trong mẫu |
|---|---|---|---:|---:|---|
| $q_1$ | `66060487` | `ValueError: numpy.ndarray size changed, may indicate binary incompatibility` | 241 | 397.882 | `t1, t2, t3` |
| $q_2$ | `75956209` | `Error "'DataFrame' object has no attribute 'append'"` | 333 | 757.797 | `t1, t2` |
| $q_3$ | `59929028` | `Python: FastAPI error 422 with POST request when sending JSON data` | 128 | 347.501 | `t1, t4` |
| $q_4$ | `58123398` | `When to use JSX.Element vs ReactNode vs ReactElement?` | 913 | 549.229 | `t4, t5` |
| $q_5$ | `77364550` | `AttributeError: module 'pkgutil' has no attribute 'ImpImporter'` | 250 | 450.353 | `t1, t3` |

| Mã nút Tag | Nhãn tên Tag (`tag`) | Cộng đồng (Leiden) | Vai trò trong mạng mẫu |
|---|---|---|---|
| $t_1$ | `python` | C2 (Python, Web & Data) | Ngôn ngữ lõi, cầu nối liên cộng đồng |
| $t_2$ | `pandas` | C2 (Python, Web & Data) | Thư viện xử lý bảng dữ liệu |
| $t_3$ | `numpy` | C2 (Python, Web & Data) | Thư viện tính toán mảng số |
| $t_4$ | `javascript` | C1 (Frontend & JS/TS) | Ngôn ngữ web, nối sang Python qua API |
| $t_5$ | `reactjs` | C1 (Frontend & JS/TS) | Framework giao diện Frontend |

#### 3.1.2. Biểu diễn Ma trận & Sơ đồ luồng minh họa
1. **Ma trận liên thuộc (Biadjacency Matrix) $M \in \{0,1\}^{|Q| \times |T|}$** của mạng hai phía Question–Tag: $M_{ij} = 1$ nếu câu hỏi $q_i$ gắn tag $t_j$, ngược lại $0$.
2. **Ma trận đồng xuất hiện $C = M^T M$** ($C_{uv} = |Q_u \cap Q_v|$, đường chéo $C_{uu} = |Q_u|$ là tần suất của tag $u$).
3. **Ma trận kề có trọng số đối xứng $A \in [0,1]^{|T'| \times |T'|}$** của mạng **vô hướng** Tag–Tag ($A_{uu} = 0$, $A_{uv} = A_{vu}$):
   $$A_{uv} = \text{Jaccard}(u, v) = \frac{C_{uv}}{C_{uu} + C_{vv} - C_{uv}}$$
4. **Ma trận xác suất lan truyền bất đối xứng $P \in [0,1]^{|T'| \times |T'|}$** của mạng **có hướng** Weighted Cascade (IC/LT), với $\sum_{u} P_{uv} = 1$:
   $$P_{uv} = p(u \to v) = \frac{A_{uv}}{\sum_{x \in N(v)} A_{xv}}$$

**Kết quả ma trận số trên đồ thị con thật 5 Câu hỏi × 5 Tags:**

$$
M_{5\times 5} = \begin{pmatrix}
1 & 1 & 1 & 0 & 0 \\
1 & 1 & 0 & 0 & 0 \\
1 & 0 & 0 & 1 & 0 \\
0 & 0 & 0 & 1 & 1 \\
1 & 0 & 1 & 0 & 0
\end{pmatrix}, \quad
A_{5\times 5} = \begin{pmatrix}
0 & 0.50 & 0.50 & 0.20 & 0 \\
0.50 & 0 & 0.33 & 0 & 0 \\
0.50 & 0.33 & 0 & 0 & 0 \\
0.20 & 0 & 0 & 0 & 0.50 \\
0 & 0 & 0 & 0.50 & 0
\end{pmatrix}, \quad
P_{5\times 5} = \begin{pmatrix}
0 & 0.60 & 0.60 & 0.29 & 0 \\
0.42 & 0 & 0.40 & 0 & 0 \\
0.42 & 0.40 & 0 & 0 & 0 \\
0.17 & 0 & 0 & 0 & 1.00 \\
0 & 0 & 0 & 0.71 & 0
\end{pmatrix}
$$

```mermaid
flowchart LR
  subgraph B["1. Mạng hai phía Question → Tag (Ma trận M)"]
    direction LR
    q1(("q1: #66060487")) --> t1["t1: python"]
    q1 --> t2["t2: pandas"]
    q1 --> t3["t3: numpy"]
    q2(("q2: #75956209")) --> t1
    q2 --> t2
    q3(("q3: #59929028")) --> t1
    q3 --> t4["t4: javascript"]
    q4(("q4: #58123398")) --> t4
    q4 --> t5["t5: reactjs"]
    q5(("q5: #77364550")) --> t1
    q5 --> t3
  end
  subgraph G["2. Phép chiếu Tag–Tag vô hướng (Ma trận A = Jaccard)"]
    direction TB
    g1(("t1: python")) ---|"0.50"| g2(("t2: pandas"))
    g1 ---|"0.50"| g3(("t3: numpy"))
    g2 ---|"0.33"| g3
    g1 ---|"0.20"| g4(("t4: javascript"))
    g4 ---|"0.50"| g5(("t5: reactjs"))
  end
  B -->|"C = MᵀM → Jaccard"| G
```

### 3.2. Mô hình đề xuất cho từng bài toán cốt lõi
1. **Phát hiện cộng đồng — Hướng tiếp cận kép (1-mode & 2-mode):**
   - **Phép chiếu 1-mode Tag–Tag — Leiden (`leidenalg.ModularityVertexPartition`):** Bổ sung pha *refinement* so với Louvain giúp bảo đảm mọi cộng đồng đều liên thông nội bộ, sau đó gán cộng đồng cho 25.162 câu hỏi bằng bỏ phiếu đa số theo tag kèm chỉ số *confidence* và *coverage*.
   - **Kiến trúc mạng hai phía có thuộc tính — Attr-BiModGNN v2 (`src/attr_bimodgnn.py`):** Mạng nơ-ron đồ thị hai phía gồm 2 tầng `BipartiteResidualLayer` và cổng dung hợp `GatedFusionInput` kết hợp ngữ nghĩa văn bản (**MiniLM 384-d** + thuộc tính metadata) với đặc trưng cấu trúc (**TruncatedSVD 128-d**), tối ưu trực tiếp **Barber's Bipartite Modularity ($Q_{\text{bip}}$)** và hỗ trợ suy luận **Cold-Start (0 cạnh)**. *(Đã tích hợp sẵn vào codebase; cần huấn luyện lại trên `questions.csv` để xuất bộ kết quả riêng cho Stack Overflow.)*
2. **Tối ưu hóa ảnh hưởng (Influence Maximization) — Mô hình đề xuất kép (`src/influence.py`):**
   - **Trên mạng Tag ($G \to DG$, 250 nút):** chuyển cạnh đồng xuất hiện thành đồ thị có hướng Weighted Cascade $p(u \to v) = w(u, v) / \sum_{x \in N(v)} w(x, v)$ và tìm $k = 10$ hạt giống bằng **CELF** trên tập mẫu *live-edge* cố định (`mc = 100`, `seed = 42`), giữ nguyên bảo đảm $(1 - 1/e)$ của Greedy nhưng giảm ~7,7× lượt đánh giá.
   - **Trên mạng hai phía Question–Tag ($B$, 25.162 câu hỏi × 7.834 tag):** bài toán **Maximum Coverage** chọn $k = 10$ câu hỏi đại diện phủ tối đa tag bằng **Exact Greedy**.
3. **Xếp hạng Câu hỏi — Mô hình đề xuất: Personalized PageRank + TOPSIS & RRF (`src/repo_ranking.py`):**
   - Kết hợp điểm cấu trúc mạng (PPR trên đồ thị hai phía) với $\log(1 + \text{score})$ và $\log(1 + \text{view\_count})$ bằng **TOPSIS** và **RRF**.
4. **Dự đoán liên kết theo lát cắt thời gian & Tiến hóa mạng động (`src/temporal_link.py`):**
   - **Link Prediction:** huấn luyện trên câu hỏi tạo `≤ 2023`, kiểm định các cạnh mới xuất hiện ở giai đoạn `2024–2026` bằng 5 độ đo cấu trúc (`Jaccard`, `Adamic–Adar`, `Resource Allocation`, `Common Neighbors`, `Preferential Attachment`) theo **ROC-AUC** và **Precision@20/@50**.
   - **Temporal SNA:** dựng 4 snapshot theo giai đoạn (`2019-2020`, `2021-2022`, `2023-2024`, `2025-2026`) để định lượng sự biến đổi mật độ, Clustering và Modularity.

---

## 4. Mục tiêu so sánh, Baseline & Tiêu chí – Thang đo đánh giá

### 4.1. Các Baseline so sánh
- **Phát hiện cộng đồng (1-mode Tag–Tag):** Louvain, Label Propagation (LPA), Girvan–Newman (đối chứng với **Leiden**).
- **Tối ưu ảnh hưởng trên mạng Tag (IC & LT):** `Top-k Degree`, `Top-k PageRank`, `Top-k Betweenness`, `Top-k Frequency`, và `Naive Greedy` (đối chứng chi phí tính toán với **CELF**).
- **Độ phủ tối đa Câu hỏi:** `Top-k Score`, `Top-k HITS Hub` (đối chứng với **Greedy Maximum Coverage**).
- **Dự đoán liên kết:** `Preferential Attachment` (baseline thuần theo bậc) đối chứng với nhóm đóng tam giác cục bộ (`Jaccard`, `Adamic–Adar`, `Resource Allocation`, `Common Neighbors`).

### 4.2. Tiêu chí đánh giá, công thức và thang đo

| Bài toán | Chỉ số đánh giá | Công thức tóm tắt | Thang đo (Miền giá trị) | Chiều tốt hơn |
|---|---|---|---|---|
| Độ trung tâm nút | **Degree, Betweenness, Closeness, Eigenvector** | $C_D(v)=\frac{\deg(v)}{n-1}$; $C_B(v)=\sum_{s\neq v\neq t}\frac{\sigma_{st}(v)}{\sigma_{st}}$; $C_C(v)=\frac{n-1}{\sum_u d(v,u)}$; $Ax=\lambda x$ | $[0, 1]$ (đã chuẩn hóa) | Cao hơn = trung tâm / cầu nối hơn |
| Cấu trúc mạng | **Density, Clustering, Avg Path, Diameter** | $D=\frac{2|E|}{n(n-1)}$; $C_i=\frac{2e_i}{k_i(k_i-1)}$; $L=\frac{1}{n(n-1)}\sum d(u,v)$ | Density, Clustering $\in [0, 1]$; Path, Diameter $\ge 1$ | Mô tả cấu trúc *small-world* |
| Phát hiện cộng đồng (1-mode) | **Weighted Modularity ($Q$)**, Trạng thái, Thời gian | $Q=\frac{1}{2m}\sum_{u,v}\left(A_{uv}-\frac{k_u k_v}{2m}\right)\delta(c_u,c_v)$ | $Q \in [-0,5;\; 1,0]$ (`> 0,3` rõ cụm; `> 0,5` rất rõ) | $Q$ cao, `COMPLETED`, nhanh |
| Đồng cộng đồng 2 phía | **Barber's Bipartite Modularity ($Q_{\text{bip}}$)** | $Q_{\text{bip}}=\frac{1}{|E|}\operatorname{Tr}\!\left(C_Q^\top\left(M-\frac{d_Q d_T^\top}{|E|}\right)C_T\right)$ | $Q_{\text{bip}} \in [-1,0;\; 1,0]$ | $Q_{\text{bip}}$ cao, không sụp cụm |
| Tag IM (IC / LT) | **Expected Spread $\sigma(S)$**, Spread %, Community Coverage, Speedup | $\sigma(S)=\frac{1}{R}\sum_{r=1}^R |\text{Reach}_r(S)|$ | $\sigma(S) \in [k, 250]$; Coverage $\in [1, 22]$ | Càng cao càng tốt |
| Question Coverage | **Tags Covered / Coverage %** | $\left|\bigcup_{q \in S} T_q\right|$ | $[0,\; 7.834]$ ($[0\%,\; 100\%]$) | Càng cao càng tốt |
| Dự đoán liên kết | **ROC-AUC**, **Precision@20**, **Precision@50** | Mann–Whitney U rank-sum; $\text{P@K}=\frac{|\text{TP}@K|}{K}$ | $\text{ROC-AUC} \in [0, 1]$; $\text{P@K} \in [0\%, 100\%]$ | Càng gần $1$ / $100\%$ càng tốt |
| Tiến hóa mạng động | **Density, Clustering, Modularity theo giai đoạn** | Tính lặp trên 4 đồ thị snapshot `2019–2026` | Density, Clustering $\in [0, 1]$; $Q \in [-0,5;\; 1,0]$ | Mô tả xu hướng dịch chuyển |

---

## 5. Kết quả thực nghiệm trên dữ liệu Stack Overflow thật

### 5.1. Độ đo cấu trúc mạng Tag & HITS (`data/analysis/summary.json`, `topic_centrality.csv`)
- **Mạng Tag–Tag (250 nút, 765 cạnh):** Density = **0,0246** · 7 thành phần liên thông (thành phần khổng lồ gồm **243 nút**) · Average Clustering = **0,4650** · Average Path Length (giant) = **3,9850** · Diameter = **8** (cấu trúc *small-world* phân cụm rất sắc nét).
- **Top 5 Tag theo Degree:** `python` (28 · 2.768 câu hỏi), `reactjs` (22 · 2.077), `javascript` (21 · 2.008), `node.js` (20 · 1.017), `c#` (18 · 990).
- **Top 5 Tag cầu nối (Betweenness):** `python` (0,1640), `docker` (0,1522), `macos` (0,1208), `node.js` (0,0947), `react-native` (0,0933).
- **HITS (Question → Tag):**
  - Top 5 Authority: `reactjs` (0,1444), `javascript` (0,1364), `typescript` (0,0644), `next.js` (0,0448), `node.js` (0,0386).
  - Top 5 Hub: `#78445719` (*Error: useActionState is not a function...*), `#71843307` (*Next.js is not recognizing '@types/react'*), `#76332429` (*Loading Indicator in NextJS App Directory*), `#68339243` (*top level await in typescript next.js*), `#77137889` (*client and server component in NextJS 13*).

### 5.2. So sánh 4 thuật toán phát hiện cộng đồng (4/4 `COMPLETED`)

| Thuật toán | Trạng thái | Số cộng đồng | Modularity ($Q$) | Thời gian (s) |
|---|---|---:|---:|---:|
| **Leiden (Đề xuất)** | `COMPLETED` | 22 | **0,8121** | 0,24 |
| Louvain (Baseline) | `COMPLETED` | 20 | 0,8108 | 0,02 |
| Girvan–Newman (`igraph` C, Baseline) | `COMPLETED` | 25 | 0,7728 | 0,48 |
| Label Propagation (Baseline) | `COMPLETED` | 56 | 0,7098 | 0,01 |

**12 cộng đồng công nghệ lớn nhất (trong 22 cộng đồng Leiden, $Q = 0,8121$, nguồn `topic_centrality.csv` & `question_communities_leiden.csv`):**

| CĐ | Hệ sinh thái công nghệ | Số Tag | Số Câu hỏi gán | Các Tag tiêu biểu (theo tần suất câu hỏi) |
|---|---|---:|---:|---|
| **C1** | **Frontend Web & JS/TS** | 41 | 5.735 | `reactjs`, `javascript`, `typescript`, `node.js`, `next.js`, `angular`, `npm`, `css` |
| **C2** | **Python, Web API & Data** | 29 | 3.015 | `python`, `python-3.x`, `pip`, `fastapi`, `pandas`, `dataframe`, `django`, `pydantic` |
| **C3** | **C / C++ & Hiệu năng hệ thống** | 22 | 1.831 | `c++`, `c`, `language-lawyer`, `c++20`, `r`, `performance`, `c++17`, `gcc` |
| **C4** | **Apple / iOS, Swift & React Native** | 22 | 2.406 | `ios`, `swift`, `swiftui`, `xcode`, `react-native`, `macos`, `expo`, `apple-m1` |
| **C5** | **Android, Java, Kotlin & Spring** | 21 | 3.423 | `android`, `java`, `kotlin`, `android-jetpack-compose`, `android-studio`, `spring-boot`, `gradle`, `spring` |
| **C6** | **C# & .NET Ecosystem** | 20 | 1.542 | `c#`, `.net`, `asp.net-core`, `visual-studio`, `.net-core`, `visual-studio-2022`, `blazor`, `.net-6.0` |
| **C7** | **Git, CI/CD, Azure & IDE** | 14 | 1.665 | `vs-code`, `github`, `git`, `github-actions`, `azure`, `gitlab`, `azure-devops`, `gitlab-ci` |
| **C8** | **Docker, Kubernetes & Linux/WSL** | 14 | 1.143 | `docker`, `kubernetes`, `docker-compose`, `linux`, `ubuntu`, `windows`, `windows-subsystem-for-linux`, `dockerfile` |
| **C9** | **Cơ sở dữ liệu & Xác thực Backend** | 12 | 298 | `postgresql`, `nestjs`, `mysql`, `authentication`, `sql`, `sql-server`, `jwt`, `prisma` |
| **C10** | **AI / ML & LLM Engineering** | 12 | 297 | `pytorch`, `tensorflow`, `jupyter-notebook`, `machine-learning`, `openai-api`, `huggingface-transformers`, `langchain`, `keras` |
| **C11** | **Vue, Vite, PHP/Laravel & Svelte** | 11 | 553 | `vue.js`, `vite`, `php`, `vuejs3`, `laravel`, `svelte`, `nuxt.js`, `vue-composition-api` |
| **C12** | **Flutter, Dart & Firebase/GCP** | 11 | 1.108 | `flutter`, `dart`, `firebase`, `google-cloud-platform`, `firebase-authentication`, `flutter-dependencies`, `google-cloud-firestore` |

*(10 cụm nhỏ còn lại gồm: Browser Automation/Selenium C13, AWS/Terraform C14, Redux C15, Go C16, Rust C17, và 5 nút tag đơn lẻ).* Trong `25.162` câu hỏi sạch, **`23.949` câu hỏi (`95,18%`)** được gán cộng đồng thành công; `1.213` câu hỏi (`4,82%`) ở trạng thái `community = 0` (chỉ gắn các tag hiếm ngoài top 250).

### 5.3. So sánh Tối ưu hóa ảnh hưởng trên mạng Tag (Weighted Cascade, $k = 10$, `mc = 100`)

| Mô hình | CELF (Đề xuất) | Top-10 Degree | Top-10 Betweenness | Top-10 Frequency | Top-10 PageRank | Cộng đồng phủ (CELF vs Degree) | Lượt đánh giá (CELF / Naive) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **IC** | **67,85** (27,1%) | 50,33 | 52,60 | 57,88 | 36,62 | **9 / 22** vs 4 / 22 | **319** / 2.455 (**7,7×**) |
| **LT** | **90,70** (36,3%) | 68,52 | 67,53 | 76,08 | 41,50 | **8 / 22** vs 4 / 22 | **321** / 2.455 (**7,6×**) |

- **Đánh giá:** CELF vượt Top-10 Degree **+34,8%** ở IC và **+32,4%** ở LT (tổng thời gian chạy **0,32 giây** cho cả 2 mô hình), phủ gấp đôi số cộng đồng (9/22 vs 4/22 ở IC), đồng thời giảm **7,6–7,7×** số lượt đánh giá so với Naive Greedy.
- **Top-10 hạt giống CELF (IC):** `reactjs`, `python`, `android`, `ios`, `c#`, `c++`, `docker`, `vue.js`, `node.js`, `github` (chọn đại diện đều khắp 9 hệ sinh thái phần mềm lớn).
- **Top-10 hạt giống CELF (LT):** `reactjs`, `python`, `ios`, `c#`, `android`, `c++`, `docker`, `npm`, `spring-boot`, `firebase`.

### 5.4. So sánh Độ phủ tối đa chọn $k = 10$ Câu hỏi (Mạng hai phía Question–Tag)

| Phương pháp | Số tag phủ được (trên 7.834) | Tỷ lệ phủ (%) |
|---|---:|---:|
| **Greedy Maximum Coverage (Đề xuất)** | **50** | **0,64%** |
| Top-10 Score (Baseline) | 35 | 0,45% |
| Top-10 HITS Hub (Baseline) | 14 | 0,18% |

*(Lưu ý: Stack Overflow giới hạn tối đa 5 tag cho mỗi câu hỏi, nên 10 câu hỏi rời nhau hoàn toàn đạt trần lý thuyết là `50` tag — **Greedy Maximum Coverage đạt đúng trần tối ưu 50/50**.)*

### 5.5. Dự đoán liên kết theo lát cắt thời gian (`link_prediction_eval.csv`, `link_prediction_top.csv`)
- **Thiết lập kiểm định:** Đồ thị huấn luyện dựng từ câu hỏi đăng `≤ 2023` (`250` nút, `756` cạnh); đánh giá trên `238` tag chung với đồ thị toàn tập (`30` cạnh mới xuất hiện trong `2024–2026` so với `27.460` cặp không có cạnh — tỷ lệ dương ngẫu nhiên chỉ `0,11%`).

| Phương pháp | ROC-AUC | Precision@20 | Precision@50 |
|---|---:|---:|---:|
| **Jaccard Coefficient (Tốt nhất ROC-AUC)** | **0,8271** | 5,0% | 4,0% |
| Adamic–Adar | 0,8243 | 5,0% | 4,0% |
| **Resource Allocation (Tốt nhất P@20)** | 0,8238 | **10,0%** | **6,0%** |
| Common Neighbors | 0,8197 | 5,0% | 6,0% |
| Preferential Attachment (Baseline) | 0,5333 | 0,0% | 0,0% |

- **Nhận xét:** Toàn bộ 4 độ đo đóng tam giác cục bộ đạt **ROC-AUC `0,820–0,827`**, vượt trội `Preferential Attachment` (**+28,6 đến +29,4 điểm phần trăm**; `Resource Allocation` đạt Precision@20 = `10,0%`, gấp **91×** chọn ngẫu nhiên).
- **Top cặp tag chưa nối được dự đoán mạnh nhất trên đồ thị hiện tại (Jaccard):** `nuxt.js ↔ vue-composition-api` (`1,0000`), `cypress ↔ playwright` (`1,0000`), `apple-silicon ↔ terminal` (`0,7500`), `hibernate ↔ spring-security` (`0,7500`), `asp.net ↔ blazor-server-side` (`0,7143`), `asp.net ↔ entity-framework-core` (`0,6667`).

### 5.6. Tiến hóa mạng Tag–Tag theo thời gian 2019–2026 (`temporal_summary.csv`, `temporal_topics.csv`)

| Giai đoạn | Số câu hỏi | Nút (Tag) | Cạnh (Câu hỏi chung) | Mật độ (Density) | Clustering TB | Cộng đồng | Modularity (Louvain) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `2019-2020` | 7.500 | 250 | 717 | 0,0230 | 0,4304 | 20 | **0,8066** |
| `2021-2022` | 9.969 | 250 | 808 | 0,0260 | 0,4428 | 18 | 0,7782 |
| `2023-2024` | 6.954 | 250 | 795 | 0,0255 | **0,4775** | 15 | 0,7966 |
| `2025-2026` | 739 | 51 | 94 | 0,0737 | 0,4183 | 7 | 0,7078 |

- **Nhận xét:** Giai đoạn `2019–2024` duy trì cấu trúc cộng đồng cực kỳ ổn định và sắc nét ($Q \in [0,778;\; 0,807]$, Clustering tăng dần từ `0,4304` lên `0,4775` phản ánh mức độ gắn kết nội cụm công nghệ ngày càng cao). Riêng lát cắt `2025-2026` có quy mô nhỏ hơn (`739` câu hỏi đạt ngưỡng `score ≥ 5` & `view_count ≥ 500`) do câu hỏi mới chưa có đủ thời gian tích lũy lượt xem và bình chọn.

---

## 6. Đánh giá & Đối chiếu với các mô hình SOTA (State-of-the-Art)

> **Lưu ý trung thực học thuật:** Các mô hình SOTA ngoài **Leiden** và **CELF** chưa được chạy thực nghiệm trực tiếp trên tập Stack Overflow này; bảng dưới đối chiếu về **cơ sở lý thuyết, độ phức tạp và phạm vi phù hợp**.

| Bài toán | Mô hình đề xuất trong dự án | Mô hình SOTA tiêu biểu | Đánh giá & Lý do chọn mô hình đề xuất |
|---|---|---|---|
| **Influence Maximization** | **CELF + Live-edge (IC/LT)** (Kempe et al. 2003; Leskovec et al. 2007) | **TIM+** (Tang et al. 2014), **IMM** (Tang et al. 2015), **OPIM-C** (Tang et al. 2018), **GCOMB / DeepIM** | IMM/OPIM-C là SOTA cho đồ thị hàng trăm nghìn nút; trên mạng Tag 250 nút / 765 cạnh, **CELF + live-edge** đạt cùng bảo đảm $(1 - 1/e)$ chỉ trong **0,32 giây**, minh bạch biên độ đóng góp $\Delta\sigma$ từng bước. |
| **Community Detection (1-mode)** | **Leiden** (Traag et al. 2019) | **Leiden**, **Infomap** (Rosvall & Bergstrom 2008), **Nested SBM** (Peixoto 2014) | **Leiden** là SOTA tối ưu modularity (bảo đảm cộng đồng liên thông) và đạt Modularity cao nhất (**0,8121**, 0,24s) trong 4 thuật toán 1-mode đã chạy. |
| **Bipartite Co-Clustering (2-mode)** | **Attr-BiModGNN v2** (Barber $Q_{\text{bip}}$ + MiniLM + SVD + Gated Fusion) | **DMoN** (Tsitsulin et al. 2023), **Spectral Co-Clustering** (Dhillon 2001), **BiMod-BRIM** (Barber 2007) | Kiến trúc đã sẵn sàng trong `src/attr_bimodgnn.py` để phân cụm đồng thời Câu hỏi–Tag trực tiếp và hỗ trợ Cold-Start 0 cạnh sau khi huấn luyện trên `questions.csv`. |
| **Question Ranking** | **Personalized PageRank + TOPSIS / RRF** | **LambdaMART**, **LightGCN / GraphSAGE** | Không cần nhãn ground-truth; minh bạch trọng số giữa độ liên quan cấu trúc và độ phổ biến (`score`, `view_count`). |
| **Link Prediction** | **Jaccard / Adamic–Adar / Resource Allocation** | **SEAL** (Zhang & Chen 2018), **Node2Vec** (Grover & Leskovec 2016) | Nhẹ, không overfitting trên đồ thị 250 nút, đạt **ROC-AUC = 0,8271** (vượt `Preferential Attachment` +29,4 điểm phần trăm). |
| **Temporal SNA** | **Chronological Snapshot SNA** (4 giai đoạn 2019–2026) | **DySAT** (Sankar et al. 2020), **TGN** (Rossi et al. 2020) | Diễn giải trực tiếp chỉ số SNA chuẩn (Density, Clustering, Modularity) qua các giai đoạn công nghệ. |

---

## 7. Ứng dụng demo (`app.py` — Streamlit)
- **Chế độ 1 — Khám phá câu hỏi** (2 tab: *Bản đồ câu hỏi* & *Xếp hạng & Đánh giá*): đồ thị tương tác phép chiếu đối ngẫu **Question–Question** (`Nút = Câu hỏi`, `Cạnh = tập Tag chung`, IDF-Cosine/Jaccard, MST Kruskal + k-NN top 5, PPR 2-hop, Top 3 cầu nối Betweenness, đường đi ngắn nhất Dijkstra, tự động tránh chồng nhãn SVG, huy hiệu vai trò nút, dãy 6 tag nổi bật 1 chạm, nút quay về nhanh, xuất `.gexf`) và tab **Xếp hạng & Đánh giá** (TOPSIS, RRF, PPR, HITS, Score, Lượt xem).
- **Chế độ 2 — Phân tích mạng Tag** (9 tab tự xuống dòng mượt trên Tablet/Mobile): Tổng quan (hộp tóm tắt mạng, bảng giới thiệu 2 đồ thị, nguồn API + Last access, 9 công thức độ đo LaTeX), Đồ thị tag (đồ thị con 250 tag + **Bản đồ toàn mạng hai phía WebGL `32.995` nút**, tùy chọn bật đủ `80.122` cạnh), Độ trung tâm (bảng độ đo gồm Degree, Betweenness, Closeness, Eigenvector, **PageRank**, **HITS**, Clustering, **Jaccard**, **Modularity $q_u$**), Cộng đồng (tự động đặt tên hệ sinh thái cho từng cộng đồng trên cả 4 thuật toán 1-mode + khung Attr-BiModGNN v2), Ảnh hưởng (IC/LT + Question Maximum Coverage), Dự đoán liên kết, Tiến hóa thời gian (`2019–2026`), Gợi ý câu hỏi, và Dữ liệu.
- **Kiểm chứng:** `tests/test_project.py` **16/16 PASS**, `scripts/verify_dashboard.py` **PASS** (`source = stackoverflow_api`), và kiểm thử giao diện trực tiếp bằng **Playwright** trên Desktop (`1280×800`), Tablet (`1024×768`) và Mobile (`390×844`) — bao gồm cả WebGL toàn mạng (`32.995` nút + `80.122` cạnh) — đạt **PASS** (`0` lỗi console/WebGL, `0` lỗi HTTP `>= 400`, `0` ngoại lệ Streamlit).

---

## 8. Hạn chế cần ghi rõ trong báo cáo
1. **Selection bias:** lấy mẫu top-voted theo 11 lát cắt `2019–2026` (`min_score = 5`, `view_count ≥ 500`) phản ánh nhóm câu hỏi chất lượng cao/được quan tâm nhiều, không đại diện cho phần đuôi dài các câu hỏi ít tương tác trên Stack Overflow.
2. **Thiên lệch tích lũy theo thời gian:** lát cắt `2025-2026` có ít câu hỏi vượt ngưỡng `view_count ≥ 500` và `score ≥ 5` hơn (`739` câu hỏi so với `9.969` ở `2021-2022`) do thời gian tích lũy ngắn hơn và xu hướng giảm lưu lượng hỏi–đáp truyền thống.
3. **Giả định học thuật của IM & đồng xuất hiện:** đồng xuất hiện tag phản ánh liên kết kỹ thuật trong cùng câu hỏi, không phải mạng tương tác xã hội giữa lập trình viên; IC/LT đo **độ lan tỏa cấu trúc** trên mạng Tag–Tag.
4. **Gephi, Docker & Attr-BiModGNN v2 trên Stack Overflow:** file `.gexf` đã xuất và kiểm tra nhất quán bằng NetworkX nhưng chưa mở bằng ứng dụng Gephi native; Docker chưa build lại; mô hình `Attr-BiModGNN v2` cần huấn luyện lại trên `data/processed/questions.csv` (Colab) để xuất bảng so sánh $Q_{\text{bip}}$ riêng cho Stack Overflow.

---

## 9. Tài liệu tham khảo (Last accessed: 2026-12-07)
- Barber, M. J. (2007). *Modularity and community detection in bipartite networks*. Physical Review E, 76(6), 066102.
- Dhillon, I. S. (2001). *Co-clustering documents and words using bipartite spectral graph partitioning*. KDD 2001.
- Tsitsulin, A., Palowitch, J., Perozzi, B., & Müller, E. (2023). *Graph Clustering with Graph Neural Networks* (DMoN). JMLR, 24(127), 1–21.
- Kempe, D., Kleinberg, J., & Tardos, É. (2003). *Maximizing the Spread of Influence through a Social Network*. KDD 2003.
- Leskovec, J. et al. (2007). *Cost-effective Outbreak Detection in Networks* (CELF). KDD 2007.
- Tang, Y., Xiao, X., & Shi, Y. (2014). *Influence Maximization: Near-Optimal Time Complexity Meets Practical Efficiency* (TIM+). SIGMOD 2014.
- Tang, Y., Shi, Y., & Xiao, X. (2015). *Influence Maximization in Near-Linear Time: A Martingale Approach* (IMM). SIGMOD 2015.
- Tang, J. et al. (2018). *Online Processing Algorithms for Influence Maximization* (OPIM-C). SIGMOD 2018.
- Blondel, V. D. et al. (2008). *Fast unfolding of communities in large networks* (Louvain). JSTAT.
- Traag, V. A., Waltman, L., & van Eck, N. J. (2019). *From Louvain to Leiden: guaranteeing well-connected communities*. Scientific Reports.
- Girvan, M., & Newman, M. E. J. (2002). *Community structure in social and biological networks*. PNAS.
- Adamic, L. A., & Adar, E. (2003). *Friends and neighbors on the Web*. Social Networks, 25(3), 211–230.
- Liben-Nowell, D., & Kleinberg, J. (2007). *The Link-Prediction Problem for Social Networks*. JASIST, 58(7), 1019–1031.
- Kleinberg, J. M. (1999). *Authoritative sources in a hyperlinked environment* (HITS). JACM.
- Hwang, C.-L., & Yoon, K. (1981). *Multiple Attribute Decision Making* (TOPSIS). Springer.
- Stack Exchange API v2.3 Documentation: `https://api.stackexchange.com/docs/questions` (last accessed: 2026-12-07).
