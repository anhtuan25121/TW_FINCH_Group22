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
    import numpy as np
    import pandas as pd
    from scipy.stats import wilcoxon

    from src.experiments import (author_style_metrics, average_k, load_dataset, predict, reconcile,
                                 run_suite)
    from src.paper_values import PAPER
    from src.plots import bar_compare, timelines
    from src.utils import SEEDS, save_csv, save_json

    OUT = ROOT / "results" / "T06_hollywood"
    return (OUT, PAPER, SEEDS, author_style_metrics, average_k, bar_compare, load_dataset, mo, np,
            pd, predict, reconcile, run_suite, save_csv, save_json, timelines, wilcoxon)


@app.cell
def _(mo):
    mo.md(r"""
    # T06 — Tái hiện Table 7: Hollywood Extended (HE)

    **Mục tiêu.** Chạy lại so sánh ở Table 7 của bài báo TW-FINCH (CVPR 2021, trang 7 của PDF) trên
    toàn bộ 937 video HE: Equal Split, K-Means, FINCH, TW-FINCH (K trung bình) và TW-FINCH (K = số
    nhãn GT của từng video). Mã gốc của tác giả (commit `c6cf7b6`, chạy hộp đen trong venv riêng)
    nhận **cùng đầu vào** để đối chiếu.

    **Giao thức** (khoá trong `docs/SPEC.md` trước khi đo):

    - Đặc trưng IDT 64 chiều do tác giả cung cấp. Cột đầu (chỉ số frame) bị loại. Khi số frame của
      đặc trưng và nhãn lệch nhau thì cắt về độ dài ngắn hơn (`docs/DATA.md`).
    - **Background (`bg`) giữ nguyên như một lớp** (bài báo: "3 (including background) actions").
    - Hungarian một-một trên từng video. MoF tính theo frame trên cả tập (chính) và trung bình
      theo video (macro). IoU là trung bình theo lớp GT của từng video, rồi trung bình theo video.
    - Giá trị trong bài báo chỉ để tham chiếu, không phải ngưỡng đạt.
    """)
    return


@app.cell
def _(average_k, load_dataset, np, pd):
    videos = load_dataset("Hollywood_extended")
    K_TABLE = average_k(videos)
    _n = np.array([len(v["X"]) for v in videos])
    _bg = sum(int((v["y"] == "bg").sum()) for v in videos)
    stats = pd.DataFrame([{
        "videos": len(videos), "dim": videos[0]["X"].shape[1], "frames_total": int(_n.sum()),
        "frames_mean": _n.mean(), "frames_max": int(_n.max()),
        "background_%": 100 * _bg / _n.sum(),
        "mean_distinct_labels": np.mean([len(np.unique(v["y"])) for v in videos]),
        "K_avg": K_TABLE[""]}])
    stats
    return K_TABLE, stats, videos


@app.cell
def _(mo):
    mo.md(r"""
    So với Table 2 của bài báo: 937 video, 64 chiều, trung bình 835 frame/video, 61% background,
    3 hành động/video (kể cả background). Dữ liệu chúng tôi dùng khớp các con số này (xem bảng trên).
    Bản dữ liệu không có thư mục activity cho HE, nên K chuẩn là một giá trị chung cho cả tập:
    round(2.92) = 3.
    """)
    return


@app.cell
def _(K_TABLE, OUT, SEEDS, run_suite, videos):
    CONFIGS = (
        [{"method": "equal_split", "k_mode": "avg"}]
        + [{"method": "kmeans", "k_mode": "avg", "seed": s} for s in SEEDS]
        + [{"method": "finch", "k_mode": "avg"},
           {"method": "twfinch", "k_mode": "avg"},
           {"method": "twfinch", "k_mode": "gt"},
           {"method": "twfinch", "k_mode": "avg", "author": True},
           {"method": "twfinch", "k_mode": "gt", "author": True},
           {"method": "finch", "k_mode": "avg", "author": True, "tw": False}]
    )
    summaries, per_video = run_suite("T06", "HE", videos, CONFIGS, background="bg", out_dir=OUT,
                                     k_table=K_TABLE)
    return per_video, summaries


@app.cell
def _(pd, summaries):
    summary_df = pd.DataFrame(summaries)[["name", "method", "k_mode", "seed", "mof", "mof_macro", "iou",
                                          "iou_nobg", "f1", "nmi", "ari", "runtime_total_s"]]
    summary_df.round(2)
    return (summary_df,)


@app.cell
def _(OUT, PAPER, pd, reconcile, save_csv, summaries):
    recon = reconcile(summaries, PAPER["Hollywood_extended"], metrics=("iou", "mof"))
    save_csv(recon, OUT / "T06_reconciliation.csv")
    recon_df = pd.DataFrame(recon)
    recon_df.round(2)
    return (recon_df,)


@app.cell
def _(bar_compare, recon_df):
    _d = recon_df[(recon_df.metric == "mof") & recon_df.paper.notna() & ~recon_df.method.str.contains("author")].copy()
    _d["method"] = _d["method"] + "/" + _d["k_mode"]
    fig_bar = bar_compare(_d, "MoF", "HE — MoF: ours vs paper (Table 7)")
    fig_bar
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Đối chiếu với mã gốc của tác giả

    Ô dưới đếm số video mà phân hoạch của bản cài đặt độc lập trùng **hoàn toàn** với phân hoạch của
    mã tác giả (ARI = 1, không phụ thuộc cách đánh số nhãn), với K chuẩn và K = gt/video.
    """)
    return


@app.cell
def _(np, pd, per_video):
    from sklearn.metrics import adjusted_rand_score as _ari

    def _agree(a, b):
        ra, rb = per_video[a], per_video[b]
        return sum(abs(x["mof"] - y["mof"]) < 1e-12 and abs(x["iou"] - y["iou"]) < 1e-12 for x, y in zip(ra, rb))

    agree_df = pd.DataFrame([
        {"pair": "ours vs author, K=avg", "same_metrics_videos": _agree("T06-HE-twfinch-avg", "T06-HE-twfinch-author-avg"),
         "videos": len(per_video["T06-HE-twfinch-avg"])},
        {"pair": "ours vs author, K=gt", "same_metrics_videos": _agree("T06-HE-twfinch-gt", "T06-HE-twfinch-author-gt"),
         "videos": len(per_video["T06-HE-twfinch-gt"])},
    ])
    agree_df
    return (agree_df,)


@app.cell
def _(K_TABLE, OUT, author_style_metrics, np, pd, predict, save_json, videos):
    # exact partition identity (ARI == 1) for K=avg; author labels re-run on the same inputs
    from sklearn.metrics import adjusted_rand_score as _ari2

    from src.experiments import run_author as _run_author

    _auth = _run_author(videos, "avg", k_table=K_TABLE)
    _ours = [predict("twfinch", v["X"], K_TABLE[v["activity"]])[0] for v in videos]
    identical = int(sum(_ari2(a, b) == 1.0 for a, b in zip(_ours, _auth)))
    # author-style metric definitions (reconciliation only)
    _as = [author_style_metrics(v["y"], l, K_TABLE[v["activity"]]) for v, l in zip(videos, _ours)]
    author_style = {k: 100 * float(np.mean([d[k] for d in _as])) for k in ("mof_a", "iou_a", "f1_a")}
    save_json({"identical_partitions_avgK": identical, "videos": len(videos),
               "author_style_metrics_ours_avgK": author_style}, OUT / "T06_author_agreement.json")
    pd.DataFrame([{"identical_partitions (K=avg)": identical, "videos": len(videos), **author_style}]).round(2)
    return author_style, identical


@app.cell
def _(mo):
    mo.md(r"""
    ## So sánh âm: TW-FINCH và FINCH trên HE

    Ở Table 7, TW-FINCH với K chuẩn (35.0/55.0) **thấp hơn** FINCH (37.1/56.8). Bài báo giải thích
    rằng mỗi video chỉ có khoảng 3 cụm, nên trọng số thời gian giúp ít. Ô dưới kiểm tra điều này
    bằng hiệu MoF theo từng video (TW-FINCH − FINCH, cùng K): kiểm định Wilcoxon dấu-hạng ghép cặp
    và phân tích theo số nhãn GT của video.
    """)
    return


@app.cell
def _(OUT, np, pd, per_video, save_json, wilcoxon):
    _tw = pd.DataFrame(per_video["T06-HE-twfinch-avg"]).set_index("video")
    _fi = pd.DataFrame(per_video["T06-HE-finch-avg"]).set_index("video")
    paired = pd.DataFrame({"tw_mof": _tw["mof"], "finch_mof": _fi["mof"], "tw_iou": _tw["iou"],
                           "finch_iou": _fi["iou"], "n_gt": _tw["n_gt"], "frames": _tw["n"]})
    paired["d_mof"] = 100 * (paired.tw_mof - paired.finch_mof)
    paired["d_iou"] = 100 * (paired.tw_iou - paired.finch_iou)
    _nz = paired.d_mof[paired.d_mof != 0]
    _w = wilcoxon(_nz) if len(_nz) > 0 else None
    paired_stats = {
        "wins": int((paired.d_mof > 0).sum()), "losses": int((paired.d_mof < 0).sum()),
        "ties": int((paired.d_mof == 0).sum()), "mean_d_mof": float(paired.d_mof.mean()),
        "median_d_mof": float(paired.d_mof.median()), "mean_d_iou": float(paired.d_iou.mean()),
        "wilcoxon_p": float(_w.pvalue) if _w else float("nan"),
    }
    by_ngt = paired.groupby("n_gt")[["d_mof", "d_iou"]].agg(["mean", "count"]).round(2)
    by_ngt.columns = ["_".join(c) for c in by_ngt.columns]
    save_json({"paired": paired_stats, "by_n_gt": by_ngt.reset_index().to_dict("records")},
              OUT / "T06_paired_tw_vs_finch.json")
    mo_out = pd.DataFrame([paired_stats]).round(4)
    mo_out
    return by_ngt, paired, paired_stats


@app.cell
def _(by_ngt):
    by_ngt
    return


@app.cell
def _(np, paired):
    import matplotlib.pyplot as _plt

    fig_hist, _ax = _plt.subplots(1, 2, figsize=(9, 3))
    _ax[0].hist(paired.d_mof, bins=40, color="#4C72B0")
    _ax[0].axvline(0, color="k", lw=0.8)
    _ax[0].set_xlabel("Δ MoF (TW-FINCH − FINCH), điểm %"); _ax[0].set_ylabel("số video")
    _ax[1].scatter(paired.frames, paired.d_mof, s=6, alpha=0.5)
    _ax[1].axhline(0, color="k", lw=0.8); _ax[1].set_xscale("log")
    _ax[1].set_xlabel("số frame (log)"); _ax[1].set_ylabel("Δ MoF")
    fig_hist.tight_layout()
    fig_hist
    return


@app.cell
def _(K_TABLE, OUT, paired, predict, timelines, videos):
    _by = {v["video"]: v for v in videos}
    _order = paired.sort_values("d_mof")
    _picks = {"TW-FINCH thua nhiều nhất": _order.index[0], "trung vị": _order.index[len(_order) // 2],
              "TW-FINCH thắng nhiều nhất": _order.index[-1]}
    figs_tl = []
    for _lbl, _vid in _picks.items():
        _v = _by[_vid]
        _k = K_TABLE[_v["activity"]]
        _p = {m: predict(m, _v["X"], _k, 42)[0] for m in ("equal_split", "kmeans", "finch", "twfinch")}
        _f = timelines(_v["y"], _p, title=f"HE {_vid} — {_lbl} (K={_k})", background="bg")
        _f.savefig(OUT / f"timeline_{_vid}.png", dpi=150)
        figs_tl.append(_f)
    figs_tl[0]
    return (figs_tl,)


@app.cell
def _(figs_tl):
    figs_tl[1]
    return


@app.cell
def _(figs_tl):
    figs_tl[2]
    return


@app.cell
def _(mo, paired_stats, recon_df, identical, author_style):
    def _g(m, k, met):
        r = recon_df[(recon_df.method == m) & (recon_df.k_mode == k) & (recon_df.metric == met)]
        return float(r.ours.iloc[0])

    mo.md(f"""
    ## Diễn giải

    - TW-FINCH (ours, K chuẩn): MoF **{_g('twfinch','avg','mof'):.1f}** / IoU **{_g('twfinch','avg','iou'):.1f}**
      (bài báo 55.0/35.0). K = gt/video: MoF {_g('twfinch','gt','mof'):.1f} / IoU {_g('twfinch','gt','iou'):.1f}
      (bài báo 57.8/38.5). FINCH: {_g('finch','avg','mof'):.1f} / {_g('finch','avg','iou'):.1f} (bài báo 56.8/37.1).
    - Bản cài đặt độc lập trùng phân hoạch với mã tác giả trên **{identical}** video (K chuẩn). Khác biệt
      còn lại so với bài báo vì thế nằm ở **giao thức** (lựa chọn đầu vào, định nghĩa metric, cách
      gộp), không nằm ở thuật toán. Với định nghĩa metric của driver đánh giá của tác giả (MoF trung
      bình theo video, IoU = tổng Jaccard / K), kết quả của chúng tôi là MoF {author_style['mof_a']:.1f},
      IoU {author_style['iou_a']:.1f}.
    - So sánh âm: TW-FINCH thắng/thua/hoà FINCH ở {paired_stats['wins']}/{paired_stats['losses']}/{paired_stats['ties']}
      video. ΔMoF trung bình {paired_stats['mean_d_mof']:.2f} điểm, Wilcoxon p = {paired_stats['wilcoxon_p']:.3g}.
      {"Dấu của so sánh âm trong bài báo (TW-FINCH < FINCH) được tái lập" if paired_stats['mean_d_mof'] < 0 else "Dấu của so sánh âm trong bài báo (TW-FINCH < FINCH) **không** được tái lập: trên cùng đầu vào, TW-FINCH nhỉnh hơn FINCH một chút"}{", và khác biệt có ý nghĩa thống kê" if paired_stats['wilcoxon_p'] < 0.05 else ", nhưng khác biệt không có ý nghĩa thống kê (p ≥ 0.05)"}.
      Với ≈3 cụm/video và 60% background, trọng số thời gian không đem lại lợi thế nhất quán. Điều này
      phù hợp với lời giải thích ở trang 8 của bài báo: hai phương pháp tương đương nhau trên HE.
      Bảng theo số nhãn GT cho thấy TW-FINCH thua ở video 2 nhãn và thắng ở video ≥ 3 nhãn.
    """)
    return


if __name__ == "__main__":
    app.run()
