import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import sys
    from pathlib import Path

    import marimo as mo

    ROOT = Path(mo.notebook_dir()).parent
    sys.path.insert(0, str(ROOT))
    import json

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import scipy as _scipy  # noqa: F401  declared so the WebAssembly runtime installs it for src/
    import sklearn as _sklearn  # noqa: F401

    from src.experiments import load_dataset, predict, run_suite
    from src.plots import aligned, timelines
    from src.utils import SEEDS, save_json

    OUT = ROOT / "results" / "T09_gesture"
    PHASES = ["Rest", "Preparation", "Stroke", "Hold", "Retraction"]
    return OUT, PHASES, ROOT, SEEDS, aligned, json, load_dataset, mo, np, pd, plt, predict, run_suite, save_json, timelines


@app.cell
def _(mo):
    mo.md(r"""
    # T09 — Tập dữ liệu mới: UCI Gesture Phase Segmentation

    **Vì sao là tập mới?** Bài báo TW-FINCH chỉ dùng 5 tập video (Breakfast, YTI, 50Salads, MPII, HE;
    Table 2, trang 5) và không nhắc đến UCI Gesture Phase Segmentation hay dữ liệu khớp xương Kinect.
    Tập này kiểm tra khả năng **chuyển giao** sang miền khác: chuỗi thời gian khớp xương 18 chiều
    (thay vì đặc trưng video), 7 chuỗi (người A, B, C kể chuyện), mỗi frame được gán một trong 5 pha
    cử chỉ.

    **Giao thức** (`docs/SPEC.md` §7, `docs/DATA.md`):

    - Mỗi tệp `*_raw.csv` là một chuỗi riêng. Đặc trưng = 18 toạ độ (tay trái/phải, đầu, cột sống, cổ
      tay trái/phải × xyz) theo thứ tự timestamp. `timestamp` và `phase` không thuộc appearance. Không
      tiền xử lý thêm.
    - Nhãn đơn lẻ "Preparação" (b1, dòng 324) được chuẩn hoá thành "Preparation".
    - **K = 5 cố định** (từ vựng pha). Mỗi pha **lặp lại nhiều lần**, nên một cụm = một pha (gồm nhiều
      đoạn rời nhau), không phải một đoạn. Không có lớp background, và "Rest" là một pha bình thường.
    """)
    return


@app.cell
def _(PHASES, json, ROOT, load_dataset, np, pd):
    gest = load_dataset("gesture")
    for _v in gest:
        _v["activity"] = "gesture"
    K_G = {"gesture": 5}
    _man = json.loads((ROOT / "data" / "processed" / "gesture_manifest.json").read_text(encoding="utf-8"))

    def _runs(y):
        return 1 + int(np.sum(y[1:] != y[:-1]))

    g_stats = pd.DataFrame([{"seq": v["video"], "frames": len(v["y"]), "segments_gt": _runs(v["y"]),
                             **{p: int((v["y"] == p).sum()) for p in PHASES}} for v in gest])
    g_stats.loc["total"] = g_stats.sum(numeric_only=True)
    canon = [m for m in _man["videos"] if m["canonicalized_rows"]]
    g_stats
    return K_G, canon, gest


@app.cell
def _(canon, mo):
    _canon_txt = "; ".join("%s (dòng %s)" % (m["video"], m["canonicalized_rows"]) for m in canon)
    mo.md(f"""
    Tổng 9 901 frame. Số **đoạn liên tục** trong GT lớn hơn nhiều so với 5 pha, vì các pha lặp lại.
    Các dòng được chuẩn hoá nhãn: {_canon_txt}.
    """)
    return


@app.cell
def _(K_G, OUT, SEEDS, gest, run_suite):
    _conf = ([{"method": "equal_split", "k_mode": "avg"}]
             + [{"method": "kmeans", "k_mode": "avg", "seed": s} for s in SEEDS]
             + [{"method": "finch", "k_mode": "avg"}, {"method": "twfinch", "k_mode": "avg"},
                {"method": "twfinch", "k_mode": "avg", "author": True}]
             + [{"method": "twfinch", "k_mode": "avg", "alpha": a, "name": f"T09-GES-twfinch-avg-a{a}"} for a in (0, 2)])
    s_g, pv_g = run_suite("T09", "GES", gest, _conf, background=None, out_dir=OUT, k_table=K_G,
                          extra_config={"K": "fixed 5 (phase vocabulary)", "features": "18 raw coordinates"})
    return pv_g, s_g


@app.cell
def _(pd, s_g):
    g_summary = pd.DataFrame(s_g)[["name", "method", "alpha", "seed", "mof", "mof_macro", "iou", "f1", "nmi", "ari", "runtime_total_s"]]
    g_summary.round(2)
    return (g_summary,)


@app.cell
def _(mo):
    mo.md(r"""
    ## Ma trận nhầm lẫn (sau Hungarian từng chuỗi) và lỗi biên

    **Lỗi biên**: biên là vị trí nhãn đổi giữa hai frame liên tiếp. Một biên dự đoán được tính đúng
    nếu cách một biên GT chưa ghép tối đa τ = 5 frame (ghép tham lam một-một). Từ đó báo precision,
    recall, F1 của biên, cùng số đoạn dự đoán so với số đoạn GT.
    """)
    return


@app.cell
def _(K_G, OUT, PHASES, SEEDS, aligned, gest, np, pd, predict, save_json):
    def _bounds(x):
        return np.nonzero(x[1:] != x[:-1])[0] + 1

    def _bf1(gt, pr, tol=5):
        g, p = list(_bounds(gt)), list(_bounds(pr))
        used, tp = set(), 0
        for b in p:
            c = [i for i, x in enumerate(g) if i not in used and abs(x - b) <= tol]
            if c:
                used.add(min(c, key=lambda i: abs(g[i] - b)))
                tp += 1
        P = tp / len(p) if p else 0.0
        R = tp / len(g) if g else 0.0
        return P, R, (2 * P * R / (P + R) if P + R else 0.0), len(p) + 1, len(g) + 1

    conf = {m: np.zeros((5, 6), dtype=int) for m in ("kmeans", "finch", "twfinch")}
    brow = []
    for _v in gest:
        for _m in ("equal_split", "kmeans", "finch", "twfinch"):
            _lab = predict(_m, _v["X"], K_G["gesture"], 42)[0]
            _gi, _pm, _cls = aligned(_v["y"], _lab)
            if _m in conf:
                for _a, _b in zip(_gi, _pm):
                    _row = PHASES.index(_cls[_a])
                    _col = PHASES.index(_cls[_b]) if _b < len(_cls) else 5
                    conf[_m][_row, _col] += 1
            P, R, F, npred, ngt = _bf1(_v["y"], _lab)
            brow.append({"seq": _v["video"], "method": _m, "boundary_P": P, "boundary_R": R, "boundary_F1": F,
                         "segments_pred": npred, "segments_gt": ngt})
    bound_df = pd.DataFrame(brow)
    bound_sum = bound_df.groupby("method")[["boundary_P", "boundary_R", "boundary_F1", "segments_pred", "segments_gt"]].mean()
    save_json({"boundary": brow, "confusion": {k: v.tolist() for k, v in conf.items()}, "phases": PHASES + ["unmatched"]},
              OUT / "T09_boundary_confusion.json")
    bound_sum.round(3)
    return bound_sum, conf


@app.cell
def _(PHASES, conf, plt):
    fig_cm, _axs = plt.subplots(1, 3, figsize=(11, 3.4))
    for _ax, (_m, _c) in zip(_axs, conf.items()):
        _n = _c / _c.sum(axis=1, keepdims=True)
        _ax.imshow(_n, cmap="Blues", vmin=0, vmax=1)
        for _i in range(5):
            for _j in range(6):
                _ax.text(_j, _i, f"{_n[_i, _j]:.2f}", ha="center", va="center", fontsize=6)
        _ax.set_xticks(range(6)); _ax.set_xticklabels([p[:4] for p in PHASES] + ["—"], fontsize=7)
        _ax.set_yticks(range(5)); _ax.set_yticklabels(PHASES, fontsize=7)
        _ax.set_title(f"{_m} (hàng = GT, cột = dự đoán đã ghép)", fontsize=8)
    fig_cm.tight_layout()
    fig_cm
    return


@app.cell
def _(K_G, OUT, gest, predict, timelines):
    _v = [v for v in gest if v["video"] == "a1"][0]
    _p = {m: predict(m, _v["X"], K_G["gesture"], 42)[0] for m in ("equal_split", "kmeans", "finch", "twfinch")}
    fig_tl = timelines(_v["y"], _p, title="Gesture a1 (K=5)")
    fig_tl.savefig(OUT / "timeline_a1.png", dpi=150)
    fig_tl
    return


@app.cell
def _(bound_sum, g_summary, mo):
    def _v(name, col="mof"):
        return float(g_summary[g_summary.name == name][col].iloc[0])

    _km = g_summary[g_summary.method == "kmeans"]
    mo.md(f"""
    ## Diễn giải và giới hạn chuyển giao

    - MoF: TW-FINCH {_v('T09-GES-twfinch-avg'):.1f}, FINCH {_v('T09-GES-finch-avg'):.1f}, K-Means
      {_km.mof.mean():.1f} ± {_km.mof.std(ddof=0):.1f} (5 seed), Equal Split {_v('T09-GES-equal_split-avg'):.1f}.
      NMI/ARI của TW-FINCH: {_v('T09-GES-twfinch-avg','nmi'):.1f}/{_v('T09-GES-twfinch-avg','ari'):.1f}.
    - **Giả thuyết (chưa kiểm chứng):** TW-FINCH ngầm giả định mỗi lớp xuất hiện thành vài khối thời gian
      liền mạch (trung bình thời gian của cụm là một toạ độ). Ở đây các pha lặp lại hàng chục lần, nên giả
      định có thể bị vi phạm. Thực nghiệm chỉ cho thấy TW-FINCH thấp hơn K-Means và FINCH. F1 biên
      (τ = 5 frame): TW-FINCH {bound_sum.loc['twfinch','boundary_F1']:.3f}, K-Means {bound_sum.loc['kmeans','boundary_F1']:.3f}. Số đoạn dự đoán
      trung bình: TW-FINCH {bound_sum.loc['twfinch','segments_pred']:.0f}, GT {bound_sum.loc['twfinch','segments_gt']:.0f}, tức TW-FINCH ít đoạn hơn nhiều so với GT.
    - Cosine trên toạ độ tuyệt đối phụ thuộc vị trí người so với cảm biến. Đây là giới hạn của đầu vào
      thô. Chúng tôi giữ nguyên để không thêm tiền xử lý chưa được duyệt (chuẩn hoá theo cột sống được
      đề xuất như hướng mở rộng).
    """)
    return


if __name__ == "__main__":
    app.run()
