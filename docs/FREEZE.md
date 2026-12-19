# FREEZE — mã và giao thức đã kiểm thử (trước khi tải mã tác giả)

- Thời điểm: 2026-12-18T02:56:24+07:00
- Kết quả kiểm thử: `pytest -q tests/` → 112 passed
- Băm SHA-256 (chuẩn hoá LF):

  - `src/model.py`: `ff4e569867f2dca7d53dfce3142ce99807b1316579da549ee4ac2a80249312cb`
  - `src/metrics.py`: `f2feacd4e1ed80101789721c82685958f83d6d23dbb309ab471672eb847cf432`
  - `src/finch_baseline.py`: `d9e7761391095b5c2ad541f789aa09d701eef3620ae755d7f2a660ecc2dcc893`
  - `docs/SPEC.md`: `1b0b9b5a880b7b202964d5fc4834be1f606e9c6f4289c599a8adc675a9d9f681`
  - `tests/test_model.py`: `4f7f7a820735e3a2f31ba8c30f28a03c009a89939695940ceae71762338e4e24`
  - `tests/test_metrics.py`: `23f067f87486de3c7ac95ba6e16a3c9778e4a328f2af58184fd09e4a86497d7a`
  - `tests/test_finch_baseline.py`: `b171907290e225ae22748380cb86036227ea5b1705400f353cd4da154b36e17a`
  - `src/utils.py`: `f2f863e283319e1bcb52da8d0851684800c3e9076bc66836fcfdc56e7e01c23d`

Sau thời điểm này, mã tác giả TW-FINCH chỉ được chạy như hộp đen trong môi trường cô lập (tools/author/, ngoài src/). Mọi thay đổi src/model.py, src/metrics.py hay docs/SPEC.md sau freeze phải được ghi lại ở mục Deviations bên dưới kèm lý do.

## Deviations sau freeze

1. **2026-12-18 ~03:40 — `src/model.py::tw_refine_to_k` chuyển sang dạng tăng dần (chỉ để tăng hiệu năng, giữ nguyên ngữ nghĩa).**
   - *Lý do:* với α = 0, mọi video HE có đúng một frame đặc trưng toàn 0 (frame 0). Vì G_f = 1 với mọi cặp, hoà tuyệt đối theo Eq. 4 nối frame này với mọi frame, nên P1 chỉ có 1 cụm. Alg. 2 phải xuất phát từ mức 0 (N cụm đơn), và bản đã freeze tính lại toàn bộ W ở mỗi bước, tức O(N³d) mỗi video (ablation T08 không chạy xong sau 13 phút).
   - *Thay đổi:* giữ ma trận W c×c giữa các cụm, mỗi bước chỉ tính lại hàng và cột của cụm vừa gộp (trung bình vẫn tính lại từ frame gốc). Cặp được chọn vẫn là liên kết 1-NN có W nhỏ nhất, phá hoà theo (min, max) nhỏ nhất: bằng argmin toàn cục ngoài chéo.
   - *Kiểm chứng:* `tests/test_refine_equivalence.py` chứa nguyên văn vòng lặp đã freeze và so sánh trên 100 cấu hình ngẫu nhiên (α ∈ {0, 0.5, 1, 2}, có frame 0, có fallback mức 0, nhiều K). Kết quả bằng nhau tuyệt đối. Kiểm tra trên dữ liệu thật: xem `docs/REFINE_EQUIVALENCE.txt`. Tổng số test: 212 passed.
   - *Băm mới:* `src/model.py`: `6bd3b95b4b3b5af32b65d4582658fc3daf0fb03e61ec5c0c24fadc051bf1a286`. SPEC không đổi. Các kết quả T06/T07/T09 chạy trước thay đổi được chạy lại bằng mã mới trong lượt audit.

2. **2026-12-18 — `src/utils.py` được chỉnh sau freeze (mã hỗ trợ, không phải thuật toán).**
   - *Phạm vi:* tiện ích chạy thí nghiệm (Tracker W&B offline, ghi JSON/CSV, băm tệp, bao `run_*`). Không còn bản trước để so sánh từng dòng, nhưng `src/model.py` (ngoài thay đổi #1) và `src/metrics.py` không đổi, và 212 kiểm thử vẫn đạt.
   - *Băm mới:* `src/utils.py`: `8f88ea2008ea6b8ebaac8aeae8194e0715157232259e7900f7cf78ac497dd191`.

3. **2026-12-18 (T15–T16) — chỉ thêm kiểm thử và script phân tích; không đổi `src/model.py`, `src/metrics.py`, `docs/SPEC.md`.**
   - `tests/test_refine_adversarial.py` (56 ca): bản "direct" độc lập (tính lại mọi trung bình/W từ frame gốc ở từng bước, không trạng thái tăng dần, không dùng hàm của `src/model.py`) so với `src.model` trên đầu vào nhỏ/đối kháng (n = 2…20, frame trùng, hàng 0, toàn 0, hoà tuyệt đối, α ∈ {0, 0.5, 1, 2}, K ∈ {1, 2, 3, n/2, n}). Cho ra kết quả giống hệt. Lưu ý rút ra: khi W chỉ khác nhau ở mức nhiễu làm tròn (~1e-17, ví dụ frame trùng nhau sau co giãn), thứ tự phá hoà phụ thuộc phép nhân ma trận; oracle vì thế dùng cùng kernel BLAS. Đây là một tính chất nhạy số của đặc tả "hoà tuyệt đối", không phải sai khác thuật toán.
   - `scripts/t15/*`, `scripts/paired_effects.py`, `scripts/wandb_manifest.py`, `scripts/verify/*`, `scripts/make_review_zip.py`: phân tích/đóng gói, không nằm trong đường tính của phương pháp.
   - **Bản gốc trước của `src/utils.py` không còn** (chỉ có băm đã ghi ở trên và băm sau chỉnh ở mục 2), nên không thể diff từng dòng; kiểm thử và kết quả chạy sạch (docs/AUDIT.md) là bằng chứng gián tiếp rằng hành vi chạy thí nghiệm không đổi.

4. **2026-12-19 (T31) — tương thích trình duyệt (WebAssembly); không đổi thuật toán, độ đo hay kết quả.**
   - `src/utils.py::code_hashes`: nếu một tệp đã khoá không có trong hệ tệp trình duyệt thì ghi `"unavailable"` thay vì ném lỗi (đường chạy Windows/Linux giữ nguyên, giá trị băm y hệt).
   - `src/data.py` (mới: nạp Gesture trong tiến trình, kiểm SHA-256, không subprocess), `src/experiments.py::run_suite` (bỏ qua cấu hình `author` khi `sys.platform == "emscripten"`, vì mã tác giả cần subprocess), `data/gesture/` (7 tệp CSV UCI CC BY 4.0, nguyên byte), `tests/test_data_autoload.py` (+6 ca; tổng 277). `src/model.py`, `src/metrics.py`, `src/finch_baseline.py`, `docs/SPEC.md` không đổi; `results/` không đổi.
   - *Băm mới:* `src/utils.py`: `aa0b07c434ad2202d7c5a5699824f422310163a6b4888a395a0ea869f1e8584b`.

5. **2026-12-19 (T32) — chế độ kết quả đã lưu cho trình duyệt; không tệp đã khoá nào thay đổi.**
   - `src/preview.py` (mới), notebook 01/02/03/05 (ô tính toán gốc giữ nguyên nội dung nhưng được bọc trong `_native()`; chỉ bỏ qua khi `PREVIEW` là `True`), `tests/test_preview.py` (mới). Đã chạy lại native cả bốn notebook ở bản sao kiểm chứng: kết quả trùng `results/` ngoài các trường thời gian chạy.
   - `src/model.py`, `src/metrics.py`, `src/finch_baseline.py`, `src/utils.py`, `docs/SPEC.md` và `results/` không đổi.
