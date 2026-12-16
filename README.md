# Stack Overflow Question–Tag SNA Explorer
# Họ tên Học viên: Nguyễn Thành Long - MSHV: 1001260011
**Đề tài:** Phân tích cấu trúc mạng thẻ công nghệ, phát hiện cộng đồng và tối ưu hóa ảnh hưởng trên hệ sinh thái câu hỏi lập trình Stack Overflow thông qua mạng Question–Tag.

**Tên tiếng Anh:** *Social Network Analysis, Community Detection, and Influence Maximization of Stack Overflow Programming Questions Based on Technology Tags*.

## Giao diện Streamlit (2 chế độ xem)

Từ thư mục `stackoverflow_question_tag_sna/`, chạy ứng dụng Streamlit:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8502
```

Mở `http://127.0.0.1:8502`. Thanh bên có đúng **2 chế độ xem**:

1. **Khám phá câu hỏi** (gồm 2 tab):
   - **Tab *Bản đồ câu hỏi*** (đọc `data/stackoverflow.db` ở chế độ chỉ đọc; có thể đổi bằng biến môi trường `SNA_DB_PATH`):
     - Chọn nhanh 1 chạm từ **dãy 6 tag nổi bật** (`#python`, `#android`, `#reactjs`, `#javascript`, `#typescript`, `#flutter`), nhập **tiêu đề câu hỏi, tag hoặc từ khóa** (`Khám phá`), hoặc chọn trong danh sách **Tag phổ biến** (`Mở tag`). Khi đổi tâm sang một câu hỏi cụ thể, hiển thị nút quay về nhanh tag mặc định.
     - Dùng phép chiếu đối ngẫu **Question–Question**: **Nút** là các **Câu hỏi** (kích thước theo `score`, màu theo cộng đồng/năm tạo, hình thoi là điểm xuất phát, viền cam nét đứt là **câu hỏi cầu nối Betweenness**, tự động ẩn nhãn chồng chéo theo độ ưu tiên), **Cạnh** đại diện cho tập các **Tag công nghệ gắn chung** (trọng số **IDF / Adamic–Adar Cosine** hoặc Jaccard, trích xuất xương sống **MST Kruskal + k-NN top 5**, mở rộng lân cận đa bước bằng **Personalized PageRank**).
     - **Rê chuột lên cạnh** để xem tooltip nổi (`câu hỏi A ↔ câu hỏi B`, điểm tương đồng, đánh dấu `MST`, danh sách tag chung). **Bấm vào nút** để xem huy hiệu vai trò (`◆ Điểm xuất phát` / `Cầu nối` / `Cộng đồng`), số câu trả lời, danh sách tag, đường tương đồng ngắn nhất Dijkstra, lọc theo năm tạo, đổi tâm bằng **Dựng đồ thị từ câu hỏi này**, **Sao chép liên kết (`?origin=`)** và tải `.gexf` cho Gephi. Hỗ trợ giao diện responsive gọn gàng trên Desktop, Tablet và Mobile.
   - **Tab *Xếp hạng & Đánh giá*** (tích hợp từ `src/repo_ranking.py`):
     - Xếp hạng câu hỏi **Theo tag** hoặc **Theo cộng đồng** bằng **TOPSIS**, **RRF (Reciprocal Rank Fusion)**, **PageRank cá nhân hóa**, **HITS**, Score hoặc Lượt xem (`view_count`), lọc theo tag chính (`primary_tag`) ngay trong tab.
2. **Phân tích mạng Tag** (đọc kết quả offline trong `data/processed` và `data/analysis`):
   - 9 tab (tự xuống dòng gọn trên Tablet/Mobile): *Tổng quan* (kèm hộp tóm tắt trực quan, bảng giới thiệu 2 đồ thị, nguồn API + Last access và 9 công thức độ đo LaTeX), *Đồ thị tag* (đồ thị con Tag–Tag 250 nút + **Bản đồ toàn mạng hai phía WebGL `32.995` nút** từ `full_network_layout.csv` có tùy chọn bật đủ `80.122` cạnh), *Độ trung tâm* (tập trung toàn bộ độ đo nút gồm **Degree**, **Betweenness**, **Closeness**, **Eigenvector**, **PageRank**, **HITS**, **Clustering**, **Jaccard**, **Modularity $q_u$**), ***Cộng đồng*** (đặt tên hệ sinh thái tự động cho từng cộng đồng trên cả 4 thuật toán 1-mode + khu vực **Attr-BiModGNN v2** hai phía khi có bộ kết quả khớp nguồn), ***Ảnh hưởng*** (IC/LT + CELF vs 4 baseline, hỗ trợ chạy live chế độ xác suất có điều kiện, và Độ phủ tối đa chọn $k$ Câu hỏi), ***Dự đoán*** (Link Prediction theo lát cắt thời gian `≤ 2023 → 2024–2026` với 5 độ đo ROC-AUC/Precision@K và vẽ cạnh dự đoán nét đứt), ***Tiến hóa*** (mạng động 4 giai đoạn `2019–2026` và quỹ đạo độ trung tâm từng tag), *Gợi ý câu hỏi*, và *Dữ liệu*.

Các chế độ xem theo thời gian, đường tương đồng và lọc cục bộ được tham khảo từ [Connected Papers](https://www.connectedpapers.com/about). Do dữ liệu Stack Overflow gồm tag và ngày đăng câu hỏi, ứng dụng dựng tương đồng dựa trên tập tag công nghệ chung và phân loại cũ hơn/mới hơn theo `created_at`.

## 1. Mục tiêu và đơn vị dữ liệu

- Thu thập tối thiểu **20.000 câu hỏi độc lập** có ít nhất một tag công nghệ hợp lệ; bản thu thập hiện tại cào **26.000 câu hỏi thô** (`data/stackoverflow.db`, `source = stackoverflow_api`) và giữ lại **25.162 câu hỏi sạch** (`minimum_20000_questions_met = true`). Số câu hỏi và số quan hệ `question–tag` (`80.122`) được thống kê **riêng biệt**, không cộng nhầm.
- API công khai `GET https://api.stackexchange.com/2.3/questions` (`site=stackoverflow`, `sort=votes`, `order=desc`, `min=5`, `pagesize=100`, 11 lát cắt thời gian `2019–2026`) lưu vào bảng SQLite chuẩn `questions` (`src/storage.py`): `question_id`, `title`, `url`, `body_excerpt`, `primary_tag`, `score`, `view_count`, `answer_count`, `is_answered`, `created_at`, `updated_at`, `tags_json`, `tag_count`, `search_slice`, `collected_at`.
- Chiến lược lấy mẫu: sắp xếp giảm dần theo `score` trong từng lát cắt thời gian `2019–2026` (260/300 request miễn phí). Đây là **lấy mẫu có chủ đích tập trung vào các câu hỏi có điểm cao**, không đại diện đồng đều cho toàn bộ hàng chục triệu câu hỏi trên Stack Overflow.

## 2. Hướng dẫn chạy Windows PowerShell

Yêu cầu Python 3.10+ (khuyến nghị 3.11/3.12). Mở terminal trong thư mục `github_repo_topic_sna`:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1. Thu thập 26.000 câu hỏi từ Stack Exchange API v2.3 (không bắt buộc key; có thể đặt $env:SO_API_KEY)
python -m src.crawl_so --db data/stackoverflow.db --target 26000 --min-score 5 --max-pages 25

# 2. Làm sạch theo bộ lọc trong src/prepare.py
python -m src.prepare --db data/stackoverflow.db --out data/processed

# 3. Tính độ đo SNA, 4 thuật toán cộng đồng, HITS, IM, Link Prediction, Temporal SNA, xuất GEXF cho Gephi
python -m src.analyze --processed data/processed --out data/analysis --algorithm leiden

# 4. Khởi chạy dashboard Streamlit
streamlit run app.py
```

Nếu script crawl bị ngắt giữa chừng, chạy lại đúng lệnh trên để **tiếp tục từ các lát cắt chưa hoàn tất trong bảng `completed_queries`**.

### Quy tắc làm sạch (`src/prepare.py`)
1. **Khử trùng lặp & giữ đầy đủ tag công nghệ Stack Overflow:** loại trùng `question_id`, giữ mọi tag khớp regex `^[a-z0-9.][a-z0-9.+#-]{0,49}$` — bảo toàn các tag chứa ký tự đặc biệt phổ biến như `c#`, `c++`, `.net`, `asp.net-core`, `node.js`, `vue.js`, `python`, `r`, `c`, `go`.
2. **Ngưỡng chất lượng:** giữ câu hỏi còn ít nhất 1 tag hợp lệ và đạt **`score ≥ 5`** (`MIN_SCORE = 5`), **`view_count ≥ 500`** (`MIN_VIEWS = 500`). Không loại tag `python`.

## 3. Chạy thử hoàn toàn offline (KHÔNG phải dữ liệu thật)

```powershell
python -m src.demo --db data/demo/stackoverflow.db --questions 480
python -m src.prepare --db data/demo/stackoverflow.db --out data/demo/processed
python -m src.analyze --processed data/demo/processed --out data/demo/analysis --min-frequency 5 --min-shared 2 --min-jaccard 0.008
streamlit run app.py
```

Trong giao diện bên trái, chọn **Phân tích mạng Tag** và sửa **Thư mục dữ liệu** thành `data/demo`. Dữ liệu `data/demo` được gắn `source=synthetic` và **không được dùng làm kết quả nghiên cứu**.

## 4. Cấu trúc dự án & sản phẩm đầu ra

```text
github_repo_topic_sna/
├── app.py                     # Streamlit dashboard (2 chế độ xem: Khám phá câu hỏi & Phân tích mạng Tag)
├── src/
│   ├── crawl_so.py            # Crawler Stack Exchange API v2.3 (/2.3/questions) có checkpoint theo lát cắt
│   ├── crawl_hf.py            # Crawler Hugging Face cũ (lưu trữ tham khảo)
│   ├── crawl.py               # Crawler GitHub cũ (lưu trữ tham khảo)
│   ├── storage.py             # SQLite schema bảng `questions`, `completed_queries`, `metadata`
│   ├── prepare.py             # Làm sạch & chuẩn hóa (regex hỗ trợ c#/c++/.net/node.js, score ≥ 5, view_count ≥ 500)
│   ├── analyze.py             # SNA, 4 thuật toán cộng đồng, HITS, IM, Link Prediction, Temporal SNA, Gephi export
│   ├── attr_bimodgnn.py       # Đồng cộng đồng 2 phía Attr-BiModGNN v2 (Barber Q_bip, loader kết quả & Cold-Start)
│   ├── influence.py           # Influence Maximization (IC/LT + CELF) & Question Maximum Coverage
│   ├── temporal_link.py       # Link Prediction theo lát cắt thời gian & Temporal Network Evolution (2019–2026)
│   ├── repo_graph.py          # Mạng lân cận Question–Question (IDF-Cosine/Jaccard, PPR 2-hop, MST+k-NN, cầu nối Betweenness)
│   ├── repo_ranking.py        # Xếp hạng câu hỏi (TOPSIS, RRF, Personalized PageRank, HITS, Score, View Count)
│   ├── repo_network/          # Thành phần đồ thị tương tác HTML/CSS/JS
│   ├── dashboard.css          # Tùy biến giao diện Streamlit
│   └── demo.py                # Synthetic data generator cho smoke test offline
├── scripts/
│   ├── verify_dashboard.py    # Kiểm tra tự động AppTest khớp 4 phân hoạch & GEXF
│   ├── docker_snapshot.py     # Sao chụp SQLite `stackoverflow.db` an toàn cho Docker
│   └── docker-start.sh        # Entrypoint container
├── tests/test_project.py      # 16 unit tests
├── report_assets/
│   └── graph_matrix_vector.{svg,png}  # Hình vẽ vectơ minh họa ma trận M, A, P
├── data/
│   ├── stackoverflow.db       # Persistent real Stack Overflow crawl DB (26.000 câu hỏi thô)
│   ├── processed/
│   │   ├── raw_questions.csv
│   │   ├── questions.csv      # 25.162 câu hỏi sạch
│   │   ├── question_tags.csv  # 80.122 liên kết Question–Tag
│   │   ├── tag_frequency.csv  # 7.834 tag duy nhất
│   │   └── manifest.json      # actual counts, source=stackoverflow_api, cleaning, sampling
│   └── analysis/
│       ├── topic_centrality.csv
│       ├── community_comparisons.csv
│       ├── topic_communities_<algo>.csv
│       ├── question_communities_<algo>.csv
│       ├── question_hubs.csv
│       ├── influence_curves.csv
│       ├── influence_seeds.csv
│       ├── question_coverage.csv
│       ├── link_prediction_eval.csv
│       ├── link_prediction_top.csv
│       ├── temporal_summary.csv
│       ├── temporal_topics.csv
│       ├── topic_network_<algo>.gexf
│       ├── full_network_layout.csv    # Tọa độ 2D igraph C DrL cho toàn bộ 32.995 nút (WebGL)
│       └── summary.json
├── REPORT_OUTLINE.md          # Báo cáo SNA đầy đủ số liệu thật Stack Overflow & đối chiếu SOTA
├── requirements.txt
└── README.md
```

## 5. Đồ thị và độ đo

### A. Mạng gốc hai phía Question–Tag
- Nhóm nút $Q$ (Câu hỏi, `25.162`) và $T$ (Tag công nghệ, `7.834`); `80.122` cạnh `question → tag`.
- **HITS** chạy trên mạng **hai phía có hướng Question → Tag** (*Hub* = câu hỏi gắn nhiều tag authority; *Authority* = tag được nhiều câu hỏi hub sử dụng).
- **Personalized PageRank** (xếp hạng câu hỏi & mở rộng lân cận 2-hop) và **Maximum Coverage** (chọn $k$ câu hỏi phủ tối đa tag) chạy trên mạng **hai phía vô hướng Question ↔ Tag**.
- **Attr-BiModGNN v2 (`src/attr_bimodgnn.py`):** đã sẵn sàng kiến trúc mô hình đồng cộng đồng 2 phía (Barber's $Q_{\text{bip}}$ + Gated Fusion); dashboard tự động hiển thị khi thư mục `data/analysis/attr_bimodgnn/` có kết quả huấn luyện khớp `dataset_source = stackoverflow_api`.

### B. Mạng Tag–Tag (đồ thị SNA chính ở chế độ *Phân tích mạng Tag*)
- Phép chiếu một phía từ mạng hai phía: **Nút = Tag** (`--min-frequency 12`, tối đa `--max-topics 250`), **Cạnh = đồng xuất hiện trên cùng câu hỏi** (`--min-shared 3`, `--min-jaccard 0.015`).
- Trọng số **Jaccard**: $|Q(a) \cap Q(b)| / |Q(a) \cup Q(b)|$. Trên dữ liệu thật: **250 nút, 765 cạnh**, Density `0,0246`, Average Clustering `0,4650`, Avg Path Length (giant) `3,9850`, Diameter `8`.
- Hỗ trợ 4 thuật toán cộng đồng (4/4 `COMPLETED`): **Leiden** (`Q = 0,8121`, 22 cộng đồng, mặc định), **Louvain** (`Q = 0,8108`, 20 cộng đồng), **Girvan–Newman** (`igraph` C, `Q = 0,7728`, 25 cộng đồng), **Label Propagation** (`Q = 0,7098`, 56 cộng đồng).
- **Tối ưu ảnh hưởng (`src/influence.py`):** chuyển sang đồ thị có hướng Weighted Cascade để chạy **IC / LT + CELF** (IC `67,85` vs Degree `50,33`; LT `90,70` vs Degree `68,52`; giảm ~7,7× lượt đánh giá), kèm **Maximum Coverage** chọn $k = 10$ câu hỏi trên mạng hai phía (Greedy phủ `50` tag vs Top-10 Score `35` tag).
- **Dự đoán liên kết & Tiến hóa thời gian (`src/temporal_link.py`):** kiểm định 5 độ đo Link Prediction theo lát cắt `≤ 2023 → 2024–2026` (**Jaccard ROC-AUC = `0,8271`** vs Preferential Attachment `0,5333`) và dựng 4 snapshot mạng động (`2019-2020`, `2021-2022`, `2023-2024`, `2025-2026`).

### C. Mạng lân cận Question–Question (chế độ *Khám phá câu hỏi*)
- Phép chiếu đối ngẫu cục bộ: **Nút = Câu hỏi** (`10`–`80` câu hỏi quanh truy vấn/tâm), **Cạnh = tập Tag công nghệ gắn chung** (trọng số **IDF-Cosine** hoặc **Jaccard**), trích xuất xương sống **MST (Kruskal) + k-NN top 5**, tô nổi Top 3 cầu nối Betweenness và đường tương đồng ngắn nhất Dijkstra.

## 6. Hạn chế cần ghi vào báo cáo

1. **Selection bias:** lấy mẫu top-voted theo 11 lát cắt `2019–2026` (`min_score = 5`, `view_count ≥ 500`) phản ánh nhóm câu hỏi chất lượng/được quan tâm cao, không đại diện đồng đều cho phần đuôi dài các câu hỏi ít tương tác trên Stack Overflow.
2. **Thiên lệch tích lũy theo thời gian:** câu hỏi năm `2025–2026` có ít thời gian tích lũy lượt xem và upvote hơn giai đoạn `2019–2024` (`739` câu hỏi đạt ngưỡng ở lát cắt `2025-2026` so với `9.969` ở `2021-2022`).
3. **Giả định IM & đồng xuất hiện:** đồng xuất hiện tag phản ánh mối liên kết kỹ thuật trong cùng câu hỏi, không phải tương tác xã hội trực tiếp giữa tác giả; IC/LT đo **độ lan tỏa cấu trúc** trên mạng Tag–Tag.
4. **Attr-BiModGNN v2 cho Stack Overflow:** mã nguồn `src/attr_bimodgnn.py` đã cập nhật khớp schema `question_id`/`tag`, nhưng bộ trọng số lưu sẵn hiện là bản huấn luyện trên Hugging Face nên dashboard tự ẩn khi xem Stack Overflow cho tới khi huấn luyện lại trên `data/processed/questions.csv`.

## 7. Test & Kiểm chứng

```powershell
python -m unittest discover -s tests -v
python scripts/verify_dashboard.py
```

Giao diện Streamlit đã được kiểm chứng trực tiếp bằng Playwright trên Desktop (`1280×800`), Tablet (`1024×768`) và Mobile (`390×844`), bao gồm bản đồ toàn mạng WebGL (`32.995` nút + tùy chọn `80.122` cạnh), công thức KaTeX và tên cộng đồng, với `0` lỗi console/WebGL, `0` lỗi HTTP `>= 400` và `0` ngoại lệ Streamlit.

## 8. Tài liệu API

- [Stack Exchange API v2.3 — Questions](https://api.stackexchange.com/docs/questions)
- [Leiden modularity partition](https://leidenalg.readthedocs.io/en/stable/reference.html)
- [Girvan–Newman edge betweenness](https://arxiv.org/abs/cond-mat/0308217)
