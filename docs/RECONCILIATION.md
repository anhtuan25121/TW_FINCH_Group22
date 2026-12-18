# Đối chiếu số liệu (T10) — sinh tự động bởi scripts/collect_results.py

Đơn vị %. Rel.% = 100·|ours − paper|/|paper|. `author` = mã tác giả (c6cf7b6) chạy hộp đen trên cùng đầu vào, đánh giá bằng metric của chúng tôi. F1: bài báo không định nghĩa, nên F1 của chúng tôi (frame-level, lớp không phải background) **không tương thích**. Các dòng F1 chỉ để tham khảo.

| Tập | Phương pháp | K | Giao thức | Metric | Ours | ±SD (seed) | Bài báo | abs | Rel.% | Ghi chú |
|---|---|---|---|---|---|---|---|---|---|---|
| HE (Table 7) | equal_split | avg |  | iou | 36.86 |  | 24.6 | 12.26 | 49.8 |  |
| HE (Table 7) | equal_split | avg |  | mof | 51.55 |  | 39.6 | 11.95 | 30.2 |  |
| HE (Table 7) | kmeans | avg |  | iou | 35.26 | 0.11 | 33.2 | 2.06 | 6.2 |  |
| HE (Table 7) | kmeans | avg |  | mof | 53.58 | 0.08 | 55.3 | 1.72 | 3.1 |  |
| HE (Table 7) | finch | avg |  | iou | 35.89 |  | 37.1 | 1.21 | 3.3 |  |
| HE (Table 7) | finch | avg |  | mof | 53.45 |  | 56.8 | 3.35 | 5.9 |  |
| HE (Table 7) | twfinch | avg |  | iou | 36.99 |  | 35.0 | 1.99 | 5.7 |  |
| HE (Table 7) | twfinch | avg |  | mof | 54.18 |  | 55.0 | 0.82 | 1.5 |  |
| HE (Table 7) | twfinch | gt |  | iou | 38.73 |  | 38.5 | 0.23 | 0.6 |  |
| HE (Table 7) | twfinch | gt |  | mof | 56.00 |  | 57.8 | 1.80 | 3.1 |  |
| HE (Table 7) | twfinch_author | avg |  | iou | 36.99 |  | 35.0 | 1.99 | 5.7 |  |
| HE (Table 7) | twfinch_author | avg |  | mof | 54.18 |  | 55.0 | 0.82 | 1.5 |  |
| HE (Table 7) | twfinch_author | gt |  | iou | 38.73 |  | 38.5 | 0.23 | 0.6 |  |
| HE (Table 7) | twfinch_author | gt |  | mof | 56.00 |  | 57.8 | 1.80 | 3.1 |  |
| HE (Table 7) | finch_author | avg |  | iou | 35.89 |  | 37.1 | 1.21 | 3.3 |  |
| HE (Table 7) | finch_author | avg |  | mof | 53.45 |  | 56.8 | 3.35 | 5.9 |  |
| YTI (Table 4 / p.7) | equal_split | avg | A | f1 | 50.08 |  | 27.8 | 22.28 | 80.2 | F1 definition not given in paper (ours: frame-level, foreground classes) |
| YTI (Table 4 / p.7) | equal_split | avg | A | mof | 50.24 |  | 30.2 | 20.04 | 66.3 |  |
| YTI (Table 4 / p.7) | kmeans | avg | A | f1 | 51.90 | 0.42 | 29.4 | 22.50 | 76.5 | F1 definition not given in paper (ours: frame-level, foreground classes) |
| YTI (Table 4 / p.7) | kmeans | avg | A | mof | 54.58 | 0.23 | 38.5 | 16.08 | 41.8 |  |
| YTI (Table 4 / p.7) | finch | avg | A | f1 | 47.75 |  | 35.4 | 12.35 | 34.9 | F1 definition not given in paper (ours: frame-level, foreground classes) |
| YTI (Table 4 / p.7) | finch | avg | A | mof | 55.07 |  | 44.8 | 10.27 | 22.9 |  |
| YTI (Table 4 / p.7) | twfinch | avg | A | f1 | 53.60 |  | 48.2 | 5.40 | 11.2 | F1 definition not given in paper (ours: frame-level, foreground classes) |
| YTI (Table 4 / p.7) | twfinch | avg | A | mof | 57.78 |  | 56.7 | 1.08 | 1.9 |  |
| YTI (Table 4 / p.7) | twfinch | gt | A | f1 | 54.02 |  | 51.9 | 2.12 | 4.1 | F1 definition not given in paper (ours: frame-level, foreground classes) |
| YTI (Table 4 / p.7) | twfinch | gt | A | mof | 59.22 |  | 58.6 | 0.62 | 1.1 |  |
| YTI (Table 4 / p.7) | twfinch_author | avg | A | f1 | 53.60 |  | 48.2 | 5.40 | 11.2 | F1 definition not given in paper (ours: frame-level, foreground classes) |
| YTI (Table 4 / p.7) | twfinch_author | avg | A | mof | 57.78 |  | 56.7 | 1.08 | 1.9 |  |
| YTI (Table 4 / p.7) | twfinch_author | gt | A | f1 | 54.02 |  | 51.9 | 2.12 | 4.1 | F1 definition not given in paper (ours: frame-level, foreground classes) |
| YTI (Table 4 / p.7) | twfinch_author | gt | A | mof | 59.22 |  | 58.6 | 0.62 | 1.1 |  |
| YTI (Table 4 / p.7) | equal_split | avg | B | mof | 36.27 |  | N/A | N/A | N/A | no published value |
| YTI (Table 4 / p.7) | kmeans | avg | B | mof | 39.93 |  | N/A | N/A | N/A | no published value |
| YTI (Table 4 / p.7) | finch | avg | B | mof | 43.57 |  | N/A | N/A | N/A | no published value |
| YTI (Table 4 / p.7) | twfinch | avg | B | mof | 42.46 |  | 43.4 | 0.94 | 2.2 |  |
| YTI (Table 4 / p.7) | twfinch | gt | B | mof | 42.79 |  | N/A | N/A | N/A | no published value |
| YTI (Table 4 / p.7) | twfinch_author | avg | B | mof | 42.27 |  | 43.4 | 1.13 | 2.6 |  |

## Định nghĩa metric của driver tác giả (chỉ để đối chiếu)

Quan sát từ `run_on_dataset.py` (hộp đen, sau freeze): MoF = trung bình accuracy theo video; IoU = Σ Jaccard theo nhãn / K; F1 = sklearn macro trên mọi nhãn (kể cả background). Áp dụng lên dự đoán TW-FINCH (K chuẩn) của chúng tôi:

- HE: MoF 55.20, IoU 35.08, F1 45.78 (bài báo MoF 55.0, IoU 35.0).
- YTI giao thức A: MoF 56.11, F1 47.68, IoU 40.02 (bài báo MoF 56.7, F1 48.2).
- Phân hoạch trùng tuyệt đối với mã tác giả (HE, K chuẩn): 936/937 video.

## Nguyên nhân sai lệch (không tinh chỉnh)

1. Cách tổng hợp metric (frame-weighted so với macro theo video; IoU chia cho K so với trung bình theo lớp).
2. Tập frame background bị loại trên YTI không được công bố; giai đoạn lọc (A so với C) cho MoF gần nhau, nên khó giải thích sai lệch ở baseline; nguyên nhân sai lệch của Equal Split/K-Means/FINCH trên YTI chưa được xác định.
3. Đầu vào: cột chỉ số frame trong đặc trưng HE; 849 video HE lệch độ dài nhãn; YTI thiếu 1 video.
4. Baseline (Equal Split, K-Means, FINCH) không được bài báo mô tả cấu hình chi tiết.
