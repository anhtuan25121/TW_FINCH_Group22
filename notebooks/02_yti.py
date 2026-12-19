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
    import matplotlib as _mpl  # noqa: F401  (lets the WebAssembly runtime install matplotlib)
    import pandas as pd
    import scipy as _scipy  # noqa: F401  (lets the WebAssembly runtime install scipy)
    import sklearn as _sklearn  # noqa: F401

    from src.experiments import (author_style_metrics, average_k, load_dataset, predict, reconcile,
                                 remove_background, run_suite)
    from src.metrics import aggregate, video_metrics
    from src.paper_values import PAPER
    from src.plots import bar_compare, timelines
    from src.preview import banner, csv, image_html, is_preview, jsn
    from src.utils import SEEDS, save_csv, save_json

    OUT = ROOT / "results" / "T07_yti"
    BG = "-1"
    PREVIEW = is_preview()  # True in the browser: render saved results, do not recompute
    return (BG, OUT, PAPER, PREVIEW, SEEDS, aggregate, author_style_metrics, average_k, banner,
            bar_compare, csv, image_html, jsn, load_dataset, mo, np, pd, predict, reconcile,
            remove_background, run_suite, save_csv, save_json, timelines, video_metrics)


@app.cell
def _(mo):
    mo.md(r"""
    # T07 — Tái hiện Table 4: Inria YouTube Instructional Videos (YTI) và độ nhạy với background

    Bài báo (trang 6–7): *"we follow previous works and remove a ratio (τ = 75%) of the background
    frames from the video sequence"*. Ở trang 7: nếu giữ toàn bộ background thì MoF giảm 56.7 → 43.4.
    Bài báo **không** nói rõ frame background nào bị loại, loại ở giai đoạn nào (trước khi phân cụm
    hay chỉ khi đánh giá), cũng không định nghĩa F1. Vì vậy chúng tôi khai báo trước
    (`docs/SPEC.md` §4, §7):

    - **Giao thức A (chính)**: *trước khi phân cụm*, trong mỗi video loại ngẫu nhiên 75% frame
      background (seed 42 + chỉ số video), giữ thứ tự thời gian rồi phân cụm trên chuỗi đã rút gọn.
      ⚠️ **Bước lọc dùng nhãn GT (label-assisted)**: phương pháp không còn hoàn toàn không giám sát.
    - **Giao thức B**: giữ toàn bộ background (đối chiếu với MoF 43.4).
    - **Giao thức C (phương án thay thế)**: phân cụm trên toàn bộ frame, chỉ loại cùng các frame
      background đó ở bước đánh giá.
    - **F1** = F1 mức frame sau Hungarian, trung bình trên các lớp không phải background. Đây là định
      nghĩa của chúng tôi, **không** được xem là trùng với cột F1 của Table 4.
    - Background (`-1`) còn lại được tính là một lớp trong Hungarian, MoF và IoU. K chuẩn tính cả
      background.
    """)
    return


@app.cell
def _(PREVIEW, banner, mo):
    banner(mo, "Inria YouTube Instructional Videos (YTI, 149 video)") if PREVIEW else None
    return


@app.cell
def _(PREVIEW, bar_compare, csv, image_html, jsn, mo, pd):
    def _saved():  # browser only: render committed files, no recompute
        # Saved-result rendering (browser): reads committed files under results/T07_yti, no recompute.
        _D = "results/T07_yti"
        _cols = ["name", "method", "k_mode", "seed", "mof", "mof_macro", "f1", "iou", "iou_nobg", "nmi", "ari",
                 "runtime_total_s"]
        _summ = pd.concat([csv(f"{_D}/T07_YTI-A_summary.csv")[_cols].assign(protocol="A"),
                           csv(f"{_D}/T07_YTI-B_summary.csv")[_cols].assign(protocol="B")]).round(2)
        _rec = csv(f"{_D}/T07_reconciliation.csv")
        _bar_d = _rec[(_rec.metric == "mof") & _rec.paper.notna() & ~_rec.method.str.contains("author")].copy()
        _bar_d["method"] = _bar_d["method"] + "/" + _bar_d["k_mode"] + "/" + _bar_d["protocol"]
        _fig_bar = bar_compare(_bar_d, "MoF", "YTI — MoF: ours vs paper (Table 4, p.7) [saved results]")
        _pc = jsn(f"{_D}/T07_protocolC_and_seeds.json")
        _sens = pd.DataFrame(_pc["filter_seed_sensitivity"])
        _auth = jsn(f"{_D}/T07_author_style_metrics.json")

        # dataset description and canonical K per activity, derived from the saved per-video files
        _pa = csv(f"{_D}/T07-YTI-A-twfinch-avg.csv")
        _pb = csv(f"{_D}/T07-YTI-B-twfinch-avg.csv")
        _ds = pd.DataFrame([{"set": _s, "videos": len(_p), "frames": int(_p["n"].sum()), "frames_mean": _p["n"].mean()}
                            for _s, _p in (("all background (B)", _pb), ("75% bg removed (A)", _pa))]).round(2)
        _kt = pd.DataFrame({"K_avg (A)": _pa.groupby("activity")["k"].first(),
                            "K_avg (B)": _pb.groupby("activity")["k"].first()}).reset_index()

        def _g(m, k, met, p):
            _r = _rec[(_rec.method == m) & (_rec.k_mode == k) & (_rec.metric == met) & (_rec.protocol == p)]
            return float(_r.ours.iloc[0])

        _txt = f"""
        - Giao thức A: TW-FINCH (K chuẩn) có MoF **{_g('twfinch','avg','mof','A'):.1f}** (bài báo 56.7) và F1 của chúng tôi
          {_g('twfinch','avg','f1','A'):.1f} (bài báo 48.2, **định nghĩa khác/không xác minh**). K = gt/video:
          MoF {_g('twfinch','gt','mof','A'):.1f} (bài báo 58.6). FINCH: {_g('finch','avg','mof','A'):.1f} (bài báo 44.8).
        - Giao thức B (toàn bộ background): MoF {_g('twfinch','avg','mof','B'):.1f} (bài báo 43.4). Giao thức C: MoF
          {_pc['protocol_C_twfinch_avg']['mof']:.1f}.
          Giao thức A và C cho MoF gần nhau, nên giai đoạn lọc ít ảnh hưởng ở đây. Chênh lệch lớn nằm giữa A và B (có chấm điểm frame background hay không).
        - Seed lọc: MoF dao động {_sens.mof.min():.2f}–{_sens.mof.max():.2f} (độ lệch chuẩn {_sens.mof.std(ddof=0):.2f}).
        - Định nghĩa của driver tác giả (F1 macro của sklearn trên mọi nhãn kể cả background, MoF trung bình theo video,
          IoU = tổng Jaccard/K): F1 {_auth['f1_a']:.1f}, MoF {_auth['mof_a']:.1f}, IoU {_auth['iou_a']:.1f}
          (chỉ để đối chiếu, không phải metric chính).
        """
        return [
            mo.vstack([mo.md("## Kết quả đã lưu (Table 4, YTI) — *saved results, not recomputed*"), mo.md("### Dữ liệu và K chuẩn theo activity (từ các file kết quả theo video đã lưu)"), _ds]),
            mo.vstack([_kt]),
            mo.vstack([mo.md("### Tóm tắt các phương pháp, giao thức A và B"), _summ]),
            mo.vstack([mo.md("### Đối chiếu với bài báo (`T07_reconciliation.csv`)"), _rec.round(2)]),
            mo.vstack([_fig_bar]),
            mo.vstack([mo.md("### Giao thức C và độ nhạy theo seed lọc"), pd.DataFrame([_pc["protocol_C_twfinch_avg"]]).round(2)]),
            mo.vstack([_sens.round(3)]),
            mo.vstack([mo.md("### Theo định nghĩa metric của driver tác giả (`T07_author_style_metrics.json`)"), pd.DataFrame([_auth]).round(2)]),
            mo.vstack([mo.md("### Timeline ví dụ (hình đã lưu)"), mo.Html(image_html(f"{_D}/timeline_changing_tire_0023.png"))]),
            mo.vstack([mo.md("### Diễn giải (từ số liệu đã lưu)"), mo.md(_txt)]),
        ]

    saved = _saved() if PREVIEW else None
    return (saved,)


@app.cell
def _(PREVIEW, saved):
    saved[0] if PREVIEW else None
    return


@app.cell
def _(PREVIEW, saved):
    saved[1] if PREVIEW else None
    return


@app.cell
def _(PREVIEW, saved):
    saved[2] if PREVIEW else None
    return


@app.cell
def _(PREVIEW, saved):
    saved[3] if PREVIEW else None
    return


@app.cell
def _(PREVIEW, saved):
    saved[4] if PREVIEW else None
    return


@app.cell
def _(PREVIEW, saved):
    saved[5] if PREVIEW else None
    return


@app.cell
def _(PREVIEW, saved):
    saved[6] if PREVIEW else None
    return


@app.cell
def _(PREVIEW, saved):
    saved[7] if PREVIEW else None
    return


@app.cell
def _(PREVIEW, saved):
    saved[8] if PREVIEW else None
    return


@app.cell
def _(PREVIEW, saved):
    saved[9] if PREVIEW else None
    return


@app.cell
def _(BG, PREVIEW, average_k, load_dataset, mo, np, pd, remove_background):
    def _native():  # guarded: skipped in the browser preview
        full = load_dataset("YTI")
        filt = remove_background(full, 0.75, BG, 42)
        K_FULL = average_k(full)
        K_FILT = average_k(filt)

        def _st(vs, name):
            n = np.array([len(v["y"]) for v in vs])
            return {"set": name, "videos": len(vs), "frames": int(n.sum()), "frames_mean": n.mean(),
                    "background_%": 100 * sum(int((v["y"] == BG).sum()) for v in vs) / n.sum()}

        yti_stats = pd.DataFrame([_st(full, "all background (B)"), _st(filt, "75% bg removed (A)")])
        _disp = yti_stats
        return (K_FILT, K_FULL, filt, full, yti_stats, _disp,)
    _res = None if PREVIEW else _native()
    K_FILT, K_FULL, filt, full, yti_stats = (None,) * 5 if _res is None else _res[:5]
    None if _res is None else _res[-1]
    return (K_FILT, K_FULL, filt, full, yti_stats)


@app.cell
def _(PREVIEW, K_FILT, K_FULL, pd):
    def _native():  # guarded: skipped in the browser preview
        _disp = pd.DataFrame({"K_avg (A)": K_FILT, "K_avg (B)": K_FULL})
        return (_disp,)
    _res = None if PREVIEW else _native()
    None if _res is None else _res[-1]
    return


@app.cell
def _(PREVIEW, BG, K_FILT, OUT, SEEDS, filt, run_suite):
    def _native():  # guarded: skipped in the browser preview
        CONF_A = (
            [{"method": "equal_split", "k_mode": "avg"}]
            + [{"method": "kmeans", "k_mode": "avg", "seed": s} for s in SEEDS]
            + [{"method": "finch", "k_mode": "avg"},
               {"method": "twfinch", "k_mode": "avg"},
               {"method": "twfinch", "k_mode": "gt"},
               {"method": "twfinch", "k_mode": "avg", "author": True},
               {"method": "twfinch", "k_mode": "gt", "author": True}]
        )
        sum_a, pv_a = run_suite("T07", "YTI-A", filt, CONF_A, background=BG, out_dir=OUT, k_table=K_FILT,
                                extra_config={"protocol": "A: 75% bg removed before clustering, filter seed 42"})
        return (pv_a, sum_a, None,)
    _res = None if PREVIEW else _native()
    pv_a, sum_a = (None,) * 2 if _res is None else _res[:2]
    return (pv_a, sum_a)


@app.cell
def _(PREVIEW, BG, K_FULL, OUT, full, run_suite):
    def _native():  # guarded: skipped in the browser preview
        CONF_B = [{"method": "equal_split", "k_mode": "avg"}, {"method": "kmeans", "k_mode": "avg", "seed": 42},
                  {"method": "finch", "k_mode": "avg"}, {"method": "twfinch", "k_mode": "avg"},
                  {"method": "twfinch", "k_mode": "gt"}, {"method": "twfinch", "k_mode": "avg", "author": True}]
        sum_b, pv_b = run_suite("T07", "YTI-B", full, CONF_B, background=BG, out_dir=OUT, k_table=K_FULL,
                                extra_config={"protocol": "B: all background kept"})
        return (pv_b, sum_b, None,)
    _res = None if PREVIEW else _native()
    pv_b, sum_b = (None,) * 2 if _res is None else _res[:2]
    return (pv_b, sum_b)


@app.cell
def _(PREVIEW, pd, sum_a, sum_b):
    def _native():  # guarded: skipped in the browser preview
        _cols = ["name", "method", "k_mode", "seed", "mof", "mof_macro", "f1", "iou", "iou_nobg", "nmi", "ari",
                 "runtime_total_s"]
        yti_summary = pd.concat([pd.DataFrame(sum_a)[_cols].assign(protocol="A"),
                                 pd.DataFrame(sum_b)[_cols].assign(protocol="B")])
        _disp = yti_summary.round(2)
        return (yti_summary, _disp,)
    _res = None if PREVIEW else _native()
    yti_summary = None if _res is None else _res[0]
    None if _res is None else _res[-1]
    return (yti_summary,)


@app.cell
def _(PREVIEW, OUT, PAPER, pd, reconcile, save_csv, sum_a, sum_b):
    def _native():  # guarded: skipped in the browser preview
        _ra = [dict(r, protocol="A") for r in reconcile(sum_a, PAPER["YTI"], metrics=("f1", "mof"))]
        _rb = [dict(r, protocol="B") for r in reconcile(sum_b, PAPER["YTI_allbg"], metrics=("mof",))]
        recon_yti = _ra + _rb
        save_csv(recon_yti, OUT / "T07_reconciliation.csv")
        recon_df = pd.DataFrame(recon_yti)
        _disp = recon_df.round(2)
        return (recon_df, _disp,)
    _res = None if PREVIEW else _native()
    recon_df = None if _res is None else _res[0]
    None if _res is None else _res[-1]
    return (recon_df,)


@app.cell
def _(PREVIEW, bar_compare, recon_df):
    def _native():  # guarded: skipped in the browser preview
        _d = recon_df[(recon_df.metric == "mof") & recon_df.paper.notna() & ~recon_df.method.str.contains("author")].copy()
        _d["method"] = _d["method"] + "/" + _d["k_mode"] + "/" + _d["protocol"]
        fig_bar = bar_compare(_d, "MoF", "YTI — MoF: ours vs paper (Table 4, p.7)")
        _disp = fig_bar
        return (_disp,)
    _res = None if PREVIEW else _native()
    None if _res is None else _res[-1]
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Giao thức C và độ nhạy theo seed lọc

    Giao thức C dùng nhãn TW-FINCH đã phân cụm trên **toàn bộ** frame (giao thức B), chỉ đánh giá trên
    các frame mà giao thức A giữ lại. Tiếp theo, chúng tôi lặp giao thức A với 5 seed lọc khác nhau để
    đo mức biến động do chọn ngẫu nhiên frame background.
    """)
    return


@app.cell
def _(PREVIEW, BG, K_FILT, K_FULL, OUT, SEEDS, aggregate, filt, full, np, pd, predict, remove_background, save_json, video_metrics):
    def _native():  # guarded: skipped in the browser preview
        _rows_c = []
        for _v, _f in zip(full, filt):
            _lab = predict("twfinch", _v["X"], K_FULL[_v["activity"]])[0]
            _rows_c.append(video_metrics(_v["y"][_f["keep"]], _lab[_f["keep"]], background=BG))
        proto_c = {k: 100 * v for k, v in aggregate(_rows_c).items() if k not in ("n_videos", "n_frames")}
        _sens = []
        for _s in SEEDS:
            _fs = remove_background(full, 0.75, BG, _s)
            _kt = {a: k for a, k in K_FILT.items()}
            _r = [video_metrics(v["y"], predict("twfinch", v["X"], _kt[v["activity"]])[0], background=BG) for v in _fs]
            _a = aggregate(_r)
            _sens.append({"filter_seed": _s, "mof": 100 * _a["mof"], "f1": 100 * _a["f1"], "iou": 100 * _a["iou"]})
        sens_df = pd.DataFrame(_sens)
        save_json({"protocol_C_twfinch_avg": proto_c, "filter_seed_sensitivity": _sens,
                   "filter_seed_mof_mean": float(sens_df.mof.mean()), "filter_seed_mof_sd": float(sens_df.mof.std(ddof=0))},
                  OUT / "T07_protocolC_and_seeds.json")
        _disp = pd.DataFrame([proto_c]).round(2)
        return (proto_c, sens_df, _disp,)
    _res = None if PREVIEW else _native()
    proto_c, sens_df = (None,) * 2 if _res is None else _res[:2]
    None if _res is None else _res[-1]
    return (proto_c, sens_df)


@app.cell
def _(PREVIEW, sens_df):
    def _native():  # guarded: skipped in the browser preview
        _disp = sens_df.round(3)
        return (_disp,)
    _res = None if PREVIEW else _native()
    None if _res is None else _res[-1]
    return


@app.cell
def _(PREVIEW, K_FILT, OUT, author_style_metrics, filt, np, pd, predict, save_json):
    def _native():  # guarded: skipped in the browser preview
        _as = [author_style_metrics(v["y"], predict("twfinch", v["X"], K_FILT[v["activity"]])[0], K_FILT[v["activity"]])
               for v in filt]
        author_style = {k: 100 * float(np.mean([d[k] for d in _as])) for k in ("mof_a", "f1_a", "iou_a")}
        save_json(author_style, OUT / "T07_author_style_metrics.json")
        _disp = pd.DataFrame([author_style]).round(2)
        return (author_style, _disp,)
    _res = None if PREVIEW else _native()
    author_style = None if _res is None else _res[0]
    None if _res is None else _res[-1]
    return (author_style,)


@app.cell
def _(PREVIEW, BG, K_FILT, OUT, filt, predict, pv_a, timelines):
    def _native():  # guarded: skipped in the browser preview
        import pandas as _pd

        _tw = _pd.DataFrame(pv_a["T07-YTI-A-twfinch-avg"]).set_index("video")
        _vid = "changing_tire_0023" if "changing_tire_0023" in _tw.index else _tw.index[0]
        _v = {v["video"]: v for v in filt}[_vid]
        _k = K_FILT[_v["activity"]]
        _p = {m: predict(m, _v["X"], _k, 42)[0] for m in ("equal_split", "kmeans", "finch", "twfinch")}
        fig_tl = timelines(_v["y"], _p, title=f"YTI {_vid} (giao thức A, K={_k}); xám = background", background=BG)
        fig_tl.savefig(OUT / f"timeline_{_vid}.png", dpi=150)
        _disp = fig_tl
        return (_disp,)
    _res = None if PREVIEW else _native()
    None if _res is None else _res[-1]
    return


@app.cell
def _(PREVIEW, author_style, mo, proto_c, recon_df, sens_df):
    def _native():  # guarded: skipped in the browser preview
        def _g(m, k, met, p):
            r = recon_df[(recon_df.method == m) & (recon_df.k_mode == k) & (recon_df.metric == met) & (recon_df.protocol == p)]
            return float(r.ours.iloc[0])
        _disp = mo.md(f"""
        ## Diễn giải

        - Giao thức A: TW-FINCH (K chuẩn) có MoF **{_g('twfinch','avg','mof','A'):.1f}** (bài báo 56.7) và F1 của chúng tôi
          {_g('twfinch','avg','f1','A'):.1f} (bài báo 48.2, **định nghĩa khác/không xác minh**). K = gt/video:
          MoF {_g('twfinch','gt','mof','A'):.1f} (bài báo 58.6). FINCH: {_g('finch','avg','mof','A'):.1f} (bài báo 44.8).
        - Giao thức B (toàn bộ background): MoF {_g('twfinch','avg','mof','B'):.1f} (bài báo 43.4). Giao thức C: MoF {proto_c['mof']:.1f}.
          Giao thức A và C cho MoF gần nhau, nên giai đoạn lọc ít ảnh hưởng ở đây. Chênh lệch lớn nằm giữa A và B
          (có chấm điểm frame background hay không).
        - Seed lọc: MoF dao động {sens_df.mof.min():.2f}–{sens_df.mof.max():.2f} (độ lệch chuẩn {sens_df.mof.std(ddof=0):.2f}).
        - Nếu dùng định nghĩa của driver tác giả (F1 macro của sklearn trên mọi nhãn kể cả background, MoF
          trung bình theo video, IoU = tổng Jaccard/K): F1 {author_style['f1_a']:.1f}, MoF {author_style['mof_a']:.1f},
          IoU {author_style['iou_a']:.1f}. Đây chỉ là đối chiếu, không phải metric chính.
        """)
        return (_disp,)
    _res = None if PREVIEW else _native()
    None if _res is None else _res[-1]
    return


if __name__ == "__main__":
    app.run()
