# Ghi chú bài báo (tham chiếu trang theo PDF CVF, số trang in 11225–11234 = trang PDF 1–10)

- **Eq. 1** (tr.3, PDF p3): G_f(i,j)=1−⟨x_i,x_j⟩ nếu i≠j, 1 nếu i=j; tích vô hướng trên vector chuẩn hoá L2 ("to ensure the distance is in the [0,1] range" — chỉ đúng nếu đặc trưng không âm; với vector có dấu khoảng cách ∈[0,2]).
- **Eq. 2** (p4): T={1..N}, G_t(i,j)=|t_i−t_j|/N nếu i≠j, 1 nếu i=j.
- **Eq. 3** (p4): W=G_f·G_t. **Eq. 4**: 1-NN theo W; đối xứng hoá G(j,i)=1; thành phần liên thông = cụm. Không có ngưỡng.
- **Alg. 1** (p5): P1 từ 1-NN; lặp: trung bình đặc trưng và *trung bình time-stamp* mỗi cụm → 1-NN TW (Eq.1–4) trên trung bình → thành phần liên thông; dừng nếu còn 1 cụm (không thêm phân hoạch 1 cụm? — "if PM has one cluster then break" → phân hoạch 1 cụm KHÔNG được thêm). Với tập trung bình, N trong Eq.2 không định nghĩa lại rõ ràng.
- **Chọn K** (p4): chọn phân hoạch có số cụm nhỏ nhất ≥ K; nếu > K thì Alg. 2.
- **Alg. 2** (p5): mỗi bước: tính lại trung bình, 1-NN TW, trong các liên kết G_M(i,j)=1 giữ đúng **một** cặp có W nhỏ nhất ("minimum temporal distance W(i,j) obtained in Eq. 3"), gộp; lặp (#cụm − K) lần.
- Ví dụ (p4): video ≈800 frame, 4 hành động GT: P1=254 cụm, sau đó 67, 20, 3, 1 → chọn 20 rồi tinh chỉnh còn 4.
- **K chuẩn** (p6, Evaluation Setup): K = số hành động trung bình của activity (làm tròn không nêu). **K=gt/video**: số hành động GT của từng video (cận trên).
- **Metric** (p5): Hungarian một-một giữa cụm dự đoán và nhãn GT **mỗi video**; MoF; F1; IoU (Jaccard); midpoint hit. Định nghĩa chính xác F1/IoU và việc xử lý background **không** được cho trong bài báo.
- **Bảng 2** (p5): HE 937 video, avg 835 frame, 64-D, 16 activity, 3 actions/video (kể cả background, p7), 61% background. YTI 150 video, 520 frame, 3000-D, 5 activity, 9 actions, 63.5% background.
- **Bảng 4** (p7) YTI: Equal Split F1/MoF 27.8/30.2; Kmeans 29.4/38.5; FINCH 35.4/44.8; TW-FINCH 48.2/56.7; TW-FINCH (K=gt/video) 51.9/58.6.
- **YTI background** (p6–7): "we follow previous works and remove a ratio (τ = 75%) of the background frames from the video sequence"; giữ toàn bộ background: MoF 56.7 → 43.4 (p7, "Impact of Background on YTI").
- **Bảng 7** (p7) HE: Equal Split IoU/MoF 24.6/39.6; Kmeans 33.2/55.3; FINCH 37.1/56.8; TW-FINCH 35.0/55.0; TW-FINCH (K=gt/video) 38.5/57.8. → TW-FINCH chuẩn **thấp hơn** FINCH (so sánh âm), bài báo giải thích do chỉ ≈3 cụm/video (p8).
- **Bảng 1/3** (p3, p6) BF: FINCH MoF 51.9, TW-FINCH 42.3/62.7 IoU/MoF; Bảng 5 FS; Bảng 6 MPII; Bảng 8 runtime (40.31 s cho 252 video BF split 1; ≈0.16 s/video).
- **Độ phức tạp** (p8): O(N²) vs FINCH O(N log N).
- **Hạn chế tác giả nêu** (p8): over-segment chuỗi liên tục do appearance kém; cùng hành động bị tách vì xa nhau về thời gian.
- Bài báo **không** công bố seed, cách làm tròn K, cách tính F1, việc tính background như một lớp trong Hungarian.
