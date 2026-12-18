# T15–T18: đối soát, chạy sạch, đóng gói (2026-12-18)

## Đối soát (T15)
- **Bảng đăng ký:** dòng Nhóm 22 vẫn liệt kê TW-FINCH CVPR 2021 (chỉ đọc). Đó là niêm yết, không phải phê duyệt của giảng viên (docs/SCOPE.md).
- **YTI 149/150:** archive có 149 đặc trưng + 149 nhãn + 149 nhãn `_idt`; chỉ `repot_0026` vắng ở cả hai. Không có cặp hợp lệ nào bị bỏ vì lỗi mã; mọi giao thức dùng đủ 149 video (results/T15_reconciliation/yti_denominators.json).
- **Khác biệt phân hoạch với mã tác giả:** HE `0910.all` và Gesture a3/b1/b3 lệch ngay ở mức P1. Đã loại trừ: hoà tuyệt đối, float32/float64, tính ngẫu nhiên, 15 biến thể W. Nguyên nhân chưa xác định (không đọc mã tác giả). YTI-B lệch 1 video.
- **Tinh chỉnh tăng dần vs thuật toán trực tiếp:** 56 ca đối kháng độc lập đều trùng (tests/test_refine_adversarial.py), cộng 100 cấu hình ngẫu nhiên và 471 video thật đã có.
- **Ablation α:** bài báo không có ablation theo α; phép quét α là mở rộng của nhóm. Hiệu ứng ghép cặp (CI bootstrap, Wilcoxon, W/L/T, d_z, biên ±1) ở results/T08C_paired_effects. p = 0.176 (HE, MoF) không chứng minh hơn hay tương đương.
- **Khoảng cách baseline FINCH 55.07 vs 44.8:** chưa giải thích được; quan sát (không phải nguyên nhân đã kiểm chứng) là baseline giao thức B gần số bài báo hơn. Không chỉnh giao thức theo bài báo.

## Chạy sạch (T16)
Thư mục `TW_FINCH_verify_20261218_1059/` (ngoài dự án): venv mới theo requirements.txt, pip check, pytest, marimo check, băm lại data.tar.gz (khớp), dựng lại cache dữ liệu (mảng giống hệt), **5 notebook mỗi cái một tiến trình** (01–04 bắt buộc + 05), kết quả/log ghi vào thư mục mới. Tất cả exit 0; **121/121 tệp kết quả giống hệt** bằng chứng cũ (bỏ trường thời gian). Manifest W&B: 74 thí nghiệm cuối ↔ 74 run offline (docs/WANDB_RUN_MANIFEST.csv, WANDB_SYNC_ALLOWLIST.txt); 121 run cũ/pilot được giữ nguyên nhưng loại khỏi kế hoạch đồng bộ. Quét riêng tư các run được chọn: 0 phát hiện không lành tính (UUID duy nhất mỗi run do W&B sinh, không phải ID phần cứng). Nhật ký cục bộ `logs/*.log` trong thư mục run có đường dẫn máy; không được đồng bộ và không được công bố.
Hash cuối: docs/FINAL_HASH_MANIFEST.json (băm lịch sử ở docs/FREEZE.md).

## Còn thiếu (không giả vờ đã xong)
GitHub công khai, 4 notebook Molab công khai, dự án W&B công khai, lưu dữ liệu lớn (HF/Kaggle) và nạp tự động, bằng chứng đóng góp từng thành viên, biên dịch XeLaTeX. Lệnh xuất bản: `TW_FINCH_handoff/PUBLICATION_COMMANDS.ps1` (chưa chạy).
