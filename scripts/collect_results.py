"""Collect reconciliation tables into docs/RECONCILIATION.md and results/reconciliation_all.csv.

Usage: .venv\\Scripts\\python scripts\\collect_results.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RES = ROOT / "results"


def fmt(x, nd=2):
    return "N/A" if pd.isna(x) else f"{x:.{nd}f}"


def main():
    parts = []
    for ds, p in (("HE (Table 7)", RES / "T06_hollywood" / "T06_reconciliation.csv"),
                  ("YTI (Table 4 / p.7)", RES / "T07_yti" / "T07_reconciliation.csv")):
        d = pd.read_csv(p)
        d.insert(0, "dataset", ds)
        parts.append(d)
    allr = pd.concat(parts, ignore_index=True)
    allr.to_csv(RES / "reconciliation_all.csv", index=False)
    he_ag = json.loads((RES / "T06_hollywood" / "T06_author_agreement.json").read_text(encoding="utf-8"))
    yas = json.loads((RES / "T07_yti" / "T07_author_style_metrics.json").read_text(encoding="utf-8"))
    L = ["# Đối chiếu số liệu (T10) — sinh tự động bởi scripts/collect_results.py", "",
         "Đơn vị %. Rel.% = 100·|ours − paper|/|paper|. `author` = mã tác giả (c6cf7b6) chạy hộp đen trên cùng đầu vào, đánh giá bằng metric của chúng tôi. "
         "F1: bài báo không định nghĩa, nên F1 của chúng tôi (frame-level, lớp không phải background) **không tương thích**. Các dòng F1 chỉ để tham khảo.", "",
         "| Tập | Phương pháp | K | Giao thức | Metric | Ours | ±SD (seed) | Bài báo | abs | Rel.% | Ghi chú |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in allr.itertuples():
        L.append(f"| {r.dataset} | {r.method} | {r.k_mode} | {getattr(r, 'protocol', '') if isinstance(getattr(r, 'protocol', ''), str) else ''} | {r.metric} | {fmt(r.ours)} | "
                 f"{fmt(r.ours_sd) if r.n_runs > 1 else ''} | {fmt(r.paper, 1)} | {fmt(r.abs_gap)} | {fmt(r.rel_gap_pct, 1)} | {r.note if isinstance(r.note, str) else ''} |")
    L += ["", "## Định nghĩa metric của driver tác giả (chỉ để đối chiếu)", "",
          "Quan sát từ `run_on_dataset.py` (hộp đen, sau freeze): MoF = trung bình accuracy theo video; IoU = Σ Jaccard theo nhãn / K; F1 = sklearn macro trên mọi nhãn (kể cả background). "
          "Áp dụng lên dự đoán TW-FINCH (K chuẩn) của chúng tôi:", "",
          f"- HE: MoF {fmt(he_ag['author_style_metrics_ours_avgK']['mof_a'])}, IoU {fmt(he_ag['author_style_metrics_ours_avgK']['iou_a'])}, F1 {fmt(he_ag['author_style_metrics_ours_avgK']['f1_a'])} (bài báo MoF 55.0, IoU 35.0).",
          f"- YTI giao thức A: MoF {fmt(yas['mof_a'])}, F1 {fmt(yas['f1_a'])}, IoU {fmt(yas['iou_a'])} (bài báo MoF 56.7, F1 48.2).",
          f"- Phân hoạch trùng tuyệt đối với mã tác giả (HE, K chuẩn): {he_ag['identical_partitions_avgK']}/{he_ag['videos']} video.", "",
          "## Nguyên nhân sai lệch (không tinh chỉnh)", "",
          "1. Cách tổng hợp metric (frame-weighted so với macro theo video; IoU chia cho K so với trung bình theo lớp).",
          "2. Tập frame background bị loại trên YTI không được công bố; giai đoạn lọc (A so với C) cho MoF gần nhau, nên khó giải thích sai lệch ở baseline; nguyên nhân sai lệch của Equal Split/K-Means/FINCH trên YTI chưa được xác định.",
          "3. Đầu vào: cột chỉ số frame trong đặc trưng HE; 849 video HE lệch độ dài nhãn; YTI thiếu 1 video.",
          "4. Baseline (Equal Split, K-Means, FINCH) không được bài báo mô tả cấu hình chi tiết."]
    (ROOT / "docs" / "RECONCILIATION.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("rows", len(allr))


if __name__ == "__main__":
    main()
