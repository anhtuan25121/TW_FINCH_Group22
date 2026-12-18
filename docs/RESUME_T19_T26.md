# Điểm dừng T19–T26 (tạm dừng theo yêu cầu người dùng)

Đã xong: T19 checklist (docs/REQUIREMENTS_CHECKLIST.md); T20 W&B (74/74 run đồng bộ, docs/WANDB_REMOTE_VERIFY.json, truy cập ẩn danh OK);
T21 preamble XeLaTeX + gói Overleaf mới (chưa biên dịch được vì máy không có TeX); T24 src/data.py tự tải/kiểm checksum (đã thử Gesture + Hollywood, cache giống hệt);
pytest 271 pass, pip check OK.
Đang chạy nền: `marimo export session` trong TW_FINCH_verify_20261218_1059\work (đã xong 04, 02, 01, 05; còn 03_ablation).
Nếu máy tắt: chạy lại chỉ 03: `marimo export session --no-sandbox --force-overwrite notebooks\03_ablation.py` trong work\ (WANDB_MODE=disabled).
Còn lại: chép session JSON (đã quét sạch 04, 02) vào notebooks/__marimo__/session/, regenerate README/audit/hash manifest, make_submission,
git init + commit + push vào https://github.com/anhtuan25121/TW_FINCH_Group22.git (repo đang trống, public), tạo link Molab, kiểm ẩn danh, báo cáo cuối.
Chưa commit/push gì.
