"""Generate README.md. Links are filled only from verified values given on the command line
or in docs/links.json; unknown links are written as "chưa xuất bản" (never invented).

Usage:
    .venv\\Scripts\\python scripts\\make_readme.py
    .venv\\Scripts\\python scripts\\make_readme.py --github https://github.com/<user>/<repo> \
        --wandb https://wandb.ai/<entity>/tw-finch-group22
docs/links.json may hold {"github": ..., "wandb_project": ..., "molab": {"01_hollywood": url, ...},
"wandb_runs": {"01_hollywood": url, ...}} after the links were checked anonymously.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

NB = [("01_hollywood", "T06 — Table 7, Hollywood Extended", "T06-HE-*"),
      ("02_yti", "T07 — Table 4 + background, YTI", "T07-YTI-*"),
      ("03_ablation", "T08 — Ablation số mũ thời gian α", "T08-*"),
      ("04_gesture", "T09 — Tập mới UCI Gesture Phase", "T09-GES-*"),
      ("05_k_sensitivity", "T08B — Độ nhạy K và thống kê phân cấp", "T08B-*")]
PENDING = "chưa xuất bản"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--github")
    ap.add_argument("--wandb")
    a = ap.parse_args()
    lp = ROOT / "docs" / "links.json"
    links = json.loads(lp.read_text(encoding="utf-8")) if lp.exists() else {}
    if a.github:
        links["github"] = a.github
    if a.wandb:
        links["wandb_project"] = a.wandb
    lp.write_text(json.dumps(links, indent=1), encoding="utf-8")
    import hashlib
    _st = ROOT / "docs" / "REPORT_STATUS.json"
    compiled = False
    if _st.exists() and (ROOT / "Report.pdf").exists():
        _d = json.loads(_st.read_text(encoding="utf-8"))
        compiled = bool(_d.get("compiled_with_xelatex")) and _d.get("report_pdf_sha256") == hashlib.sha256((ROOT / "Report.pdf").read_bytes()).hexdigest()
    gh = links.get("github")
    mw = {k: links.get("molab_wasm", {}).get(k, PENDING) for k in ("01_hollywood", "02_yti", "03_ablation", "04_gesture", "05_k_sensitivity")}
    wb = links.get("wandb_project")
    sums = json.loads((ROOT / "data" / "CHECKSUMS.json").read_text(encoding="utf-8"))
    rows = []
    for nb, desc, runs in NB:
        mol = links.get("molab", {}).get(nb, PENDING)
        wr = links.get("wandb_runs", {}).get(nb, (f"{wb} (group/runs `{runs}`)" if wb else f"{PENDING} (offline runs `{runs}`)"))
        rows.append(f"| [`notebooks/{nb}.py`](notebooks/{nb}.py) | {desc} | {mol} | {wr} |")
    txt = f"""# TW-FINCH — Tái lập *Temporally-Weighted Hierarchical Clustering for Unsupervised Action Segmentation* (CVPR 2021)

Đồ án môn CSC14004 Khai thác dữ liệu và ứng dụng (24KHMT1), **Nhóm 22**, đề tài phân cụm, phạm vi cốt lõi.

| Thành viên | MSSV |
|---|---|
| Nguyễn Hồng Phúc | 22127333 |
| Nguyễn Anh Tuấn | 19127615 |

- Bài báo: M. S. Sarfraz, N. Murray, V. Sharma, A. Diba, L. Van Gool, R. Stiefelhagen, CVPR 2021, pp. 11225–11234 — [`paper/paper.pdf`](paper/paper.pdf) (SHA-256 `349e71c70e55c961537a9fbb8cf413bcbbe402896c783c0140388bd5fa8b1201`, nguồn CVF Open Access). Hội nghị CVPR: CORE A*.
- Báo cáo: [`Report.pdf`](Report.pdf) (tiếng Việt, định dạng IEEE conference). Mã nguồn LaTeX: [`report/main.tex`](report/main.tex), gói Overleaf: `report/build/overleaf_TW_FINCH.zip` (biên dịch bằng XeLaTeX).
- Repository GitHub: {gh or PENDING}
- Dự án W&B: {wb or (PENDING + " — các run được ghi offline trong `logs/wandb/`, hướng dẫn đồng bộ ở `docs/WANDB_PRIVACY.md`")}

## Phân công công việc

| Hạng mục | Người phụ trách |
|---|---|
| Đọc hiểu, phân tích bài báo (Phần A) | Nguyễn Anh Tuấn (19127615) |
| Cài đặt `src/`, kiểm thử | Nguyễn Anh Tuấn (19127615) |
| Thực nghiệm T06–T09, W&B | Nguyễn Anh Tuấn (19127615) |
| Báo cáo, README, bảo vệ | Nguyễn Hồng Phúc (22127333) |

*Bảng phân công do nhóm xác nhận; không phải bằng chứng đóng góp được kiểm chứng độc lập (lịch sử Git chỉ gồm các commit tổng hợp). Mã nguồn, thực nghiệm và báo cáo được thực hiện với sự hỗ trợ của trợ lý AI (Claude, Anthropic); người phụ trách chịu trách nhiệm giải thích toàn bộ nội dung khi vấn đáp.*


## Cấu trúc

```
src/model.py           TW-FINCH cài đặt độc lập (Eq. 1–4, Alg. 1–2)
src/metrics.py         Hungarian, MoF (frame/macro), IoU, F1, NMI, ARI
src/finch_baseline.py  FINCH 2019 (baseline tiền nhiệm, bản cài đặt của nhóm)
src/utils.py           baseline, IO, hash, W&B (offline mặc định, tắt thu thập máy/mã)
src/experiments.py     chạy theo video, đối chiếu, chạy mã tác giả hộp đen
notebooks/             5 notebook marimo: 01–04 bắt buộc (T06–T09), 05 bổ sung (độ nhạy K)
tests/                 pytest (brute-force, biên, metric)
scripts/               tải/chuẩn bị dữ liệu, launcher, README, kiểm tra W&B, audit
results/               CSV/JSON đầy đủ độ chính xác + hình
report/                main.tex, content.py, build_report.py, figures/
docs/                  SCOPE, PAPER_NOTES, SPEC, FREEZE, DATA, RECONCILIATION, WANDB_PRIVACY, AUDIT, PROGRESS
```

## Cài đặt và chạy (Windows, PowerShell)

```powershell
python -m venv .venv
.venv\\Scripts\\python -m pip install -r requirements.txt
.venv\\Scripts\\python -m pytest -q tests
# dữ liệu: notebook tự tải + kiểm tra + dựng cache lần đầu (src/data.py; TWFINCH_AUTO_DOWNLOAD=0 để tắt). Chạy tay nếu muốn:
.venv\\Scripts\\python -I -X utf8 scripts\\fetch_data.py gesture
.venv\\Scripts\\python -I -X utf8 scripts\\fetch_data.py authors
.venv\\Scripts\\python -I -X utf8 scripts\\prepare_data.py extract Hollywood_extended YTI
.venv\\Scripts\\python -I -X utf8 scripts\\prepare_data.py cache Hollywood_extended YTI gesture
# so sánh với mã tác giả (hộp đen, commit c6cf7b6, venv riêng) — bắt buộc cho các cột "author"
git clone https://github.com/ssarfraz/FINCH-Clustering.git tools\\author_repo
mkdir tools\\author_c6cf7b6; git -C tools\\author_repo archive c6cf7b6 TW-FINCH | tar -x -C tools\\author_c6cf7b6
python -m venv tools\\author_venv; tools\\author_venv\\Scripts\\python -m pip install numpy==2.5.5 scipy==1.18.1 scikit-learn==1.10.0 pandas==3.1.2
# chạy notebook (mỗi notebook một tiến trình, từ trạng thái sạch)
$env:WANDB_MODE="offline"
.venv\\Scripts\\python -X utf8 notebooks\\01_hollywood.py
.venv\\Scripts\\python -X utf8 notebooks\\02_yti.py
.venv\\Scripts\\python -X utf8 notebooks\\03_ablation.py
.venv\\Scripts\\python -X utf8 notebooks\\04_gesture.py
.venv\\Scripts\\python -X utf8 notebooks\\05_k_sensitivity.py
.venv\\Scripts\\python scripts\\collect_results.py
.venv\\Scripts\\python -X utf8 report\\build_report.py
```

Hoặc chạy toàn bộ (idempotent, có thể chạy lại sau khi gián đoạn): `powershell -ExecutionPolicy Bypass -File scripts\\run_all.ps1`.
Xem tương tác: `.venv\\Scripts\\marimo edit notebooks\\01_hollywood.py`.

## Notebook ↔ Molab ↔ W&B

| Notebook | Thực nghiệm | Molab (công khai) | W&B |
|---|---|---|---|
{chr(10).join(rows)}

## Chế độ chạy của từng notebook

Trạng thái chỉ ghi **PASS** khi đã được chạy/kiểm thật (ngày kiểm: 2026-12-19, Microsoft Edge, hồ sơ mới, không đăng nhập: tự chạy khi mở, *Re-run all cells*, rồi chạy riêng từng ô). Xem trước tĩnh dùng tệp `notebooks/__marimo__/session/*.json`.

| Notebook | Xem trước tĩnh (Molab) | WebAssembly (`…/wasm`) | Molab Cloud Server | Python trên máy (Windows) — tính đầy đủ |
|---|---|---|---|---|
| `01_hollywood` | PASS (ẩn danh) | **Hiển thị kết quả đã lưu** (không tính lại): bảng Table 7, đối chiếu mã tác giả, so sánh âm, timeline; 0 lỗi, 0 cảnh báo. {mw["01_hollywood"]} | Chưa xác minh | PASS (~5–8 phút) |
| `02_yti` | PASS (ẩn danh) | **Hiển thị kết quả đã lưu** (không tính lại): giao thức A/B/C, seed lọc, timeline; 0 lỗi, 0 cảnh báo. {mw["02_yti"]} | Chưa xác minh | PASS (~17–80 phút) |
| `03_ablation` | PASS (ẩn danh) | **Hiển thị kết quả đã lưu** (không tính lại): ablation α, phân mảnh, boxplot, timeline; 0 lỗi, 0 cảnh báo. {mw["03_ablation"]} | Chưa xác minh | PASS (~52 phút) |
| `04_gesture` | PASS (ẩn danh) | **Tính toán thật, PASS** — chạy đủ trong trình duyệt; 0 lỗi, 0 cảnh báo, số liệu khớp bản chạy trên máy: MoF TW-FINCH 39,8 / FINCH 44,1 / K-Means 44,2 / Equal Split 34,1. Liên kết: {mw["04_gesture"]} | Chưa xác minh | PASS (~15 giây) |
| `05_k_sensitivity` | PASS (ẩn danh) | **Hiển thị kết quả đã lưu** (không tính lại): độ nhạy K, thống kê phân cấp, độ trễ 1-NN; 0 lỗi, 0 cảnh báo. {mw["05_k_sensitivity"]} | Chưa xác minh | PASS (~10 phút) |

Ghi chú:
- **Molab Cloud Server chưa được xác minh** cho bất kỳ notebook nào (nhóm chưa đăng nhập được Molab). Xem trước tĩnh và WebAssembly **không** phải là thực thi trên máy chủ Molab.
- Ở WebAssembly, notebook 01/02/03/05 đọc các tệp JSON/CSV/PNG đã commit trong `results/` và ghi rõ đây là kết quả **đã tính trước ở chế độ native**; chúng **không** tải kho dữ liệu 4 GB và **không** chạy lại thí nghiệm. Mỗi ô tính toán gốc được bọc trong `_native()` và chỉ chạy khi `PREVIEW` là `False`; trong trình duyệt các biến đầu ra nhận giá trị `None` (không phải số liệu) nên *Run All* hay chạy riêng từng ô đều không gây `NameError`. Xem `src/preview.py`, `tests/test_preview.py`. Chỉ notebook 04 thực sự tính toán trong trình duyệt.
- Trong WebAssembly, notebook 04 bỏ qua cấu hình so sánh với mã tác giả (cần tiến trình con); bảng có ít hơn một dòng "twfinch_author" so với bản chạy trên máy. Dữ liệu Gesture được nạp từ bản sao nguyên byte `data/gesture/` (UCI, CC BY 4.0, kiểm SHA-256) vì trình duyệt không tải trực tiếp được từ UCI (thiếu CORS).
- Hollywood Extended và YouTube Instructions **không** được đăng lên GitHub/HF/Kaggle (quyền phân phối lại chưa rõ); tái tạo đầy đủ bằng cách chạy trên máy (xem các lệnh ở trên).
- Yêu cầu của trang môn học là xuất bản notebook lên Molab và đặt liên kết công khai trong README để người chấm đọc mã mà không cần cài marimo; không yêu cầu chạy trên máy chủ Molab.

## Trạng thái các yêu cầu công bố (trung thực)

| Yêu cầu | Trạng thái |
|---|---|
| Repository GitHub công khai | {("**CÓ** — " + gh + " (kiểm tra truy cập ẩn danh ở `docs/PUBLICATION_STATUS.md`)") if gh else "**CHƯA**"} |
| 5 notebook Molab có liên kết xem công khai (01–05) | {"**CÓ** (xem bảng trên) — trang đồ án yêu cầu liên kết xem công khai; việc chạy trên Molab Cloud Server chưa xác minh — chi tiết ở `docs/PUBLICATION_STATUS.md`" if all(links.get("molab", {}).get(n) for n in ("01_hollywood","02_yti","03_ablation","04_gesture","05_k_sensitivity")) else "**CHƯA** — bảng trên ghi `chưa xuất bản`"} |
| Một dự án W&B công khai chứa mọi thí nghiệm cuối | {("**CÓ** — " + wb + " — 74 run cuối đã đồng bộ và đối chiếu với kết quả cục bộ (`docs/WANDB_REMOTE_VERIFY.json`)") if wb else "**CHƯA**"} |
| Dữ liệu lớn (HF/Kaggle) | **ĐÁP ỨNG MỘT PHẦN** — notebook tự tải từ nguồn của tác giả, có kiểm kích thước và SHA-256 (`src/data.py`). Chưa có bản HF/Kaggle: không tìm thấy bản sao có sẵn, và không nguồn gốc nào cấp quyền đăng lại. Bằng chứng: [`docs/DATA_HOSTING.md`](docs/DATA_HOSTING.md) |
| `paper/paper.pdf`, `Report.pdf` ở gốc | Có |
| Phân công công việc | **Do nhóm xác nhận** (Nguyễn Anh Tuấn: ba hạng mục; Nguyễn Hồng Phúc: báo cáo, README, bảo vệ); chưa có bằng chứng độc lập về đóng góp từng người (lịch sử Git chỉ là commit tổng hợp) |
| Biên dịch XeLaTeX | {"**CÓ** — `Report.pdf` được biên dịch bằng XeLaTeX trên Overleaf từ `report/main.tex` (PDF do nhóm cung cấp, đã kiểm tra bằng `scripts/install_compiled_pdf.py`)" if compiled else "**CHƯA** — `Report.pdf` hiện là bản ReportLab dự phòng; biên dịch `report/build/overleaf_TW_FINCH.zip` bằng XeLaTeX trên Overleaf rồi chạy `scripts/install_compiled_pdf.py`"} |

## Dữ liệu

| Tập | Phiên bản | Nguồn gốc | Tệp tải về |
|---|---|---|---|
| Hollywood Extended (937 video, IDT 64 chiều) | Bản của tác giả TW-FINCH, 2021-11-27 | [Bojanowski và cộng sự, ECCV 2014](https://www.di.ens.fr/willow/research/actionordering/); đặc trưng do tác giả SCT cung cấp | `data.tar.gz` |
| YouTube Instructions, YTI (149 video, 3000 chiều) | Bản của tác giả TW-FINCH, 2021-11-27 | [Alayrac và cộng sự, CVPR 2016](https://www.di.ens.fr/willow/research/instructionvideos/) | `data.tar.gz` |
| UCI Gesture Phase Segmentation (7 tệp `*_raw.csv`) | UCI #302, CC BY 4.0 | [UCI ML Repository](https://archive.ics.uci.edu/dataset/302/gesture+phase+segmentation) | `gesture_phase_segmentation.zip`; bản sao nguyên byte ở `data/gesture/` |

Hollywood Extended và YTI **không** nằm trong repo hay trên HF/Kaggle vì chưa có quyền đăng lại ([`docs/DATA_HOSTING.md`](docs/DATA_HOSTING.md)). Khi chạy trên máy, notebook tự tải các tệp sau bằng `scripts/fetch_data.py`:

| Tệp | Nguồn | Kích thước | SHA-256 |
|---|---|---|---|
| data.tar.gz | {sums['data.tar.gz']['share']} (tác giả TW-FINCH) | {sums['data.tar.gz']['size']} B | `{sums['data.tar.gz']['sha256']}` |
| gesture_phase_segmentation.zip | {sums['gesture_phase_segmentation.zip']['share']} | {sums['gesture_phase_segmentation.zip']['size']} B | `{sums['gesture_phase_segmentation.zip']['sha256']}` |

Chi tiết căn chỉnh và kiểm tra: [`docs/DATA.md`](docs/DATA.md).

## Kết quả chính

Xem [`docs/RECONCILIATION.md`](docs/RECONCILIATION.md) và `results/`. Mã tác giả chỉ được chạy như hộp đen để đối chiếu (không sao chép, không import vào phương pháp của nhóm). Mã của nhóm được khoá bằng băm trước khi xem mã tác giả ([`docs/FREEZE.md`](docs/FREEZE.md)).
"""
    (ROOT / "README.md").write_text(txt, encoding="utf-8")
    print("README.md written; github:", bool(gh), "wandb:", bool(wb))


if __name__ == "__main__":
    main()
