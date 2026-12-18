# SPEC — TW-FINCH (khoá trước khi đo, viết chỉ từ bài báo, 2026-12-18)

Nguồn: Eq. 1–4 (PDF tr.3–4), Algorithm 1–2 (tr.5), Evaluation Setup (tr.5–6). Chưa đọc mã tác giả khi viết tài liệu này.

## 1. Đồ thị TW (Eq. 1–4)
Video có N frame, X ∈ R^{N×d}, nhãn thời gian t_i = i (i = 1..N).

- **Chuẩn hoá L2**: x̂_i = x_i/‖x_i‖. Nếu ‖x_i‖ = 0 thì x̂_i = 0 (⟨x̂_i, ·⟩ = 0, nên G_f = 1). Không cắt (clip) giá trị.
- **G_f(i,j) = 1 − ⟨x̂_i, x̂_j⟩** khi i ≠ j. Với đặc trưng có dấu, G_f ∈ [0, 2] (bài báo nói [0,1] chỉ đúng với đặc trưng không âm). Chúng tôi giữ nguyên, không dịch hay cắt. Sai số số học âm rất nhỏ được kẹp về 0 (max(·,0)).
- **G_t(i,j) = |t_i − t_j| / N** khi i ≠ j. Ở các tầng trên, t là trung bình nhãn thời gian frame gốc của cụm, còn N là số frame gốc. Chia cho hằng số không đổi argmin của 1-NN hay cặp nhỏ nhất ở Alg. 2, nên lựa chọn N không ảnh hưởng kết quả.
- **W = G_f · G_t^α**, α = 1 là phương pháp chính (Eq. 3). Ablation (T08): α ∈ {0, 0.5, 1, 2}. Với α = 0, hệ số thời gian là 1 cho mọi i ≠ j (kể cả G_t = 0), tức không có trọng số thời gian.
- **Đường chéo**: Eq. 1–2 đặt giá trị 1 trên đường chéo, nghĩa là W(i,i) = 1. Vì W ngoài chéo có thể > 1 với đặc trưng có dấu, chúng tôi **loại trừ** tự liên kết một cách tường minh (W(i,i) = +∞) thay vì dựa vào giá trị 1.
- **1-NN (Eq. 4)**: G(i,j) = 1 nếu W(i,j) = min_{j'≠i} W(i,j'). **Hoà chính xác**: theo nghĩa đen của Eq. 4, mọi j đạt min (so sánh bằng `==` trên float64) đều được nối. Không ngưỡng.
- **Đối xứng hoá**: G ← G ∨ Gᵀ. **Cụm** = các thành phần liên thông (scipy `connected_components`, undirected), id cụm đánh số theo chỉ số frame nhỏ nhất.
- **Tiết kiệm RAM**: tính W theo khối hàng (mặc định 1024 hàng), chỉ giữ các cạnh 1-NN thưa (COO). Kết quả giống hệt bản dense (được kiểm thử).
- Không giả định cụm liên tục theo thời gian: một cụm có thể gồm nhiều đoạn rời nhau.

## 2. Phân cấp (Algorithm 1)
1. P1 = các thành phần liên thông của đồ thị trên frame.
2. Lặp khi phân hoạch hiện tại có ≥ 2 cụm: tính M (trung bình của **đặc trưng gốc X chưa chuẩn hoá** trong mỗi cụm, tính lại từ frame gốc chứ không lấy trung bình của trung bình) và T_M (trung bình t gốc). Dựng đồ thị TW trên (M, T_M), lấy thành phần liên thông P_M. Nếu P_M chỉ có 1 cụm thì **dừng và không thêm** phân hoạch đó. Ngược lại ánh xạ P_M về frame gốc và thêm vào S.
3. **Dừng**: với c ≥ 2 nút, mỗi nút có ít nhất một cạnh, nên số cụm giảm nghiêm ngặt (≤ ⌊c/2⌋). Thuật toán kết thúc sau tối đa ⌈log2 N⌉ vòng.
4. Trường hợp biên: N = 1 cho S = [một cụm]. N = 2: P1 = 1 cụm.

## 3. Chọn K và tinh chỉnh (Algorithm 2)
- K hợp lệ: số nguyên 1 ≤ K ≤ N. Ngoài khoảng này thì `ValueError`.
- Mức được chọn: phân hoạch trong S có **số cụm nhỏ nhất ≥ K**. **Nếu không có mức nào đủ điều kiện** (K > |P1|), dùng mức 0 = mỗi frame một cụm (N cụm ≥ K). Đây là mở rộng do chúng tôi khai báo, được ghi vào `source_level = 0` và đếm trong kết quả.
- Mỗi bước tinh chỉnh: tính lại M, T_M từ frame gốc, dựng W giữa các cụm (đường chéo bị loại), lấy các liên kết 1-NN theo Eq. 4, rồi trong các liên kết đó chọn **đúng một** cặp (i,j) có W nhỏ nhất và gộp. Cặp có W nhỏ nhất toàn cục luôn là một liên kết 1-NN, nên tương đương với argmin toàn cục ngoài chéo. Hoà được phá bằng (min(i,j), max(i,j)) nhỏ nhất theo thứ tự từ điển, trên id cụm đánh số theo frame nhỏ nhất. Lặp đến khi còn K cụm.
- Nhãn đầu ra được đánh lại 0..K−1 theo thứ tự xuất hiện đầu tiên.

## 4. Dữ liệu và phạm vi
- **HE (Table 7)**: toàn bộ video có trong bản dữ liệu tác giả, đặc trưng như cung cấp, **giữ background như một lớp** (bài báo tr.7: "3 (including background) actions"). Không tiền xử lý thêm.
- **YTI (Table 4)**: 150 video, 3000-D.
  - *Giao thức chính (A, có dùng nhãn: label-assisted)*: trước khi phân cụm, trong mỗi video loại bỏ τ = 75% số frame background (chọn ngẫu nhiên đều, `numpy.random.default_rng(42 + video_index)`, số frame loại = round(0.75·n_bg)). Giữ thứ tự thời gian, đặt lại t = 1..N'. Phân cụm và đánh giá trên chuỗi đã rút gọn, background còn lại là một lớp. Bước này dùng nhãn GT nên được gắn cờ rõ là "label-assisted filtering" như bài báo và các công trình trước.
  - *Giao thức B (toàn bộ background)*: không loại frame nào (so với MoF 43.4).
  - *Giao thức C (phương án thay thế, báo cáo riêng)*: phân cụm trên toàn bộ frame, chỉ loại 75% background (cùng tập frame như A) ở bước đánh giá.
  - Độ nhạy theo seed lọc: lặp A với seed gốc {42, 43, 44, 45, 46}.
- Định dạng nhãn background được xác định khi kiểm tra dữ liệu (ghi vào docs/DATA.md), không thay đổi giao thức.

## 5. K
- **K chuẩn (average-K)**: với mỗi activity, K = round_half_up(trung bình số nhãn GT khác nhau trong mỗi video của activity đó, **tính cả background** nếu có, trên chuỗi đã xử lý). round_half_up(x) = ⌊x + 0.5⌋. K luôn bị kẹp vào [1, N].
- **K = gt/video**: số nhãn GT khác nhau của từng video (cận trên, dùng nhãn; giao thức đã được bài báo khai báo).
- Nhãn chỉ dùng cho: đánh giá, K (hai giao thức trên), và bộ lọc background YTI (giao thức A/C). Không chọn thiết lập nào dựa trên mức khớp với số liệu bài báo.

## 6. Baseline
- **Equal Split**: frame i (0-based) thuộc cụm ⌊i·K/N⌋.
- **K-Means**: scikit-learn KMeans(n_clusters=K, n_init=10, random_state=seed) trên đặc trưng gốc. Seed chính 42, lặp seed {42..46}.
- **FINCH (thuần)**: bản cài đặt độc lập của nhóm cho FINCH 2019, metric cosine, mean_mode="sample", Alg. 2 tới K. Kiểm thử lại trong dự án này. Không dùng gói của tác giả trong phương pháp.
- **TW-FINCH (ours)**: src/model.py.
- **TW-FINCH (tác giả)**: chỉ chạy hộp đen sau khi freeze (T05).

## 7. Metric (mỗi video, Hungarian một-một)
- Ma trận giao C[g,c] = số frame có nhãn GT g và cụm dự đoán c. Dùng `scipy.optimize.linear_sum_assignment(C, maximize=True)` (chữ nhật). Cụm hoặc lớp không được ghép sẽ tính là sai.
- **ACC ≡ MoF** (chỉ đếm một lần): số frame đúng sau ghép.
  - *MoF frame-weighted (chính)* = Σ_video đúng / Σ_video N.
  - *MoF macro-video* = trung bình MoF từng video.
- **IoU** (mỗi video): trung bình trên các lớp GT có mặt (kể cả background khi là lớp) của |A_g ∩ B_{π(g)}| / |A_g ∪ B_{π(g)}|. Lớp không được ghép cho 0. Tập dữ liệu: trung bình macro theo video. Phương án phụ: IoU không tính lớp background.
- **F1 (YTI, định nghĩa của chúng tôi, chưa xác minh là F1 của bài báo)**: mỗi video, với mỗi lớp GT không phải background, P = |A_g∩B_π(g)|/|B_π(g)| và R = |A_g∩B_π(g)|/|A_g|, F1_g = 2PR/(P+R) (0 nếu không ghép). F1 video = trung bình theo lớp, sau đó trung bình macro theo video. Bài báo không định nghĩa F1, nên giá trị này **không** được coi là tương đương với cột F1-Score của Table 4. Độ lệch được báo kèm cảnh báo.
- **NMI**: sklearn `normalized_mutual_info_score(average_method="arithmetic")` mỗi video, rồi trung bình macro. **ARI**: sklearn `adjusted_rand_score` mỗi video, trung bình macro. Video chỉ có một lớp và một cụm: NMI = ARI = 1 theo quy ước của sklearn (ghi lại số video như vậy).
- Gesture (T09): mỗi chuỗi *_raw.csv là một "video", K = 5 (từ vựng pha), nhãn "Preparação" được chuẩn hoá thành "Preparation" khi đánh giá.

## 8. Tổng hợp và báo cáo
- Kết quả từng video (K, số cụm, source_level, độ dài mỗi phân hoạch, runtime, metric) được lưu CSV/JSON đầy đủ độ chính xác.
- Độ lệch: |ours − paper| và 100·|ours − paper|/|paper| chỉ cho các metric so sánh được. Ngược lại ghi N/A kèm lý do.
