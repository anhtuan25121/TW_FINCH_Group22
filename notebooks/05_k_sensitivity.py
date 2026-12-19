import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import math
    import sys
    from pathlib import Path

    import marimo as mo

    ROOT = Path(mo.notebook_dir()).parent
    sys.path.insert(0, str(ROOT))
    import numpy as np
    import pandas as pd
    import scipy as _scipy  # noqa: F401  (lets the WebAssembly runtime install scipy)
    import sklearn as _sklearn  # noqa: F401

    from src.experiments import average_k, load_dataset, remove_background, run_suite
    from src.model import tw_finch_hierarchy, tw_first_neighbor_graph
    from src.preview import banner, is_preview, jsn
    from src.utils import save_json

    OUT = ROOT / "results" / "T08B_k_sensitivity"
    PREVIEW = is_preview()  # True in the browser: render saved results, do not recompute
    return (OUT, PREVIEW, average_k, banner, jsn, load_dataset, math, mo, np, pd, remove_background, run_suite,
            save_json, tw_finch_hierarchy, tw_first_neighbor_graph)


@app.cell
def _(mo):
    mo.md(r"""
    # T08B — Độ nhạy với K và cấu trúc phân cấp trên dữ liệu thật

    Bài báo chỉ khảo sát K ở một chỗ (Breakfast: K = số hành động *tối đa* của activity thì MoF giảm
    còn 57.8, trang 6). Chúng tôi làm tương tự trên HE và YTI (giao thức A): dịch K chuẩn đi
    δ ∈ {−2, −1, 0, +1, +2, +4} (HE: K ∈ {2,…,7}), giữ mọi thiết lập khác, so TW-FINCH với FINCH.
    K không được chọn theo kết quả: cả bảng được báo cáo.

    Phần thứ hai thống kê phân cấp Alg. 1 trên dữ liệu thật: số cụm ở P₁, số mức, và kiểm tra giới hạn
    $C_{\ell+1} \le \lfloor C_\ell / 2 \rfloor$ cùng $\#\text{mức} \le \lceil \log_2 N \rceil$ (Mệnh đề 1 trong báo cáo).
    """)
    return


@app.cell
def _(PREVIEW, banner, mo):
    banner(mo, "Hollywood Extended và YTI") if PREVIEW else None
    return


@app.cell
def _(PREVIEW, jsn, mo, pd):
    def _saved():  # browser only: render committed files, no recompute
        # Saved-result rendering (browser): reads committed files under results/T08B_k_sensitivity, no recompute.
        import matplotlib.pyplot as _plt

        _D = "results/T08B_k_sensitivity"
        _ks = pd.DataFrame(jsn(f"{_D}/T08B_ksens.json"))
        _hier = pd.DataFrame(jsn(f"{_D}/T08B_hierarchy_stats.json"))
        _lag = pd.DataFrame(jsn(f"{_D}/T08B_lag_stats.json"))
        _fig, _ax = _plt.subplots(1, 2, figsize=(9, 3))
        for _a, _ds in zip(_ax, ("YTI-A", "HE")):
            for _m, _c in (("twfinch", "#4C72B0"), ("finch", "#DD8452")):
                _d = _ks[(_ks.dataset == _ds) & (_ks.method == _m)].sort_values("k_offset")
                _a.plot(_d.k_offset, _d.mof, "o-", color=_c, label=_m)
            _a.set_title(_ds + (": δ = K − K_chuẩn" if _ds == "YTI-A" else ": K"), fontsize=9)
            _a.set_ylabel("MoF (%)"); _a.legend(fontsize=8)
        _fig.tight_layout()
        _y = _ks[_ks.dataset == "YTI-A"].pivot(index="k_offset", columns="method", values="mof")
        _h = _ks[_ks.dataset == "HE"].pivot(index="k_offset", columns="method", values="mof")
        _txt = f"""
        - **YTI-A:** MoF của TW-FINCH / FINCH ở δ = 0 là {_y.loc[0,'twfinch']:.1f} / {_y.loc[0,'finch']:.1f}; ở δ = +4 là
          {_y.loc[4,'twfinch']:.1f} / {_y.loc[4,'finch']:.1f}. Khi K lớn hơn số hành động thật, mỗi phương pháp chia nhỏ hơn.
        - **HE:** MoF của TW-FINCH / FINCH ở K = 3 là {_h.loc[3,'twfinch']:.1f} / {_h.loc[3,'finch']:.1f}; ở K = 7 là
          {_h.loc[7,'twfinch']:.1f} / {_h.loc[7,'finch']:.1f}.
        - **Phân cấp:** số video thoả giới hạn giảm một nửa mỗi mức: HE {int(_hier.loc[0,'halving_ok'])}/{int(_hier.loc[0,'videos'])},
          YTI-A {int(_hier.loc[1,'halving_ok'])}/{int(_hier.loc[1,'videos'])}; số mức ≤ ⌈log₂N⌉: HE
          {int(_hier.loc[0,'levels_le_log2N'])}/{int(_hier.loc[0,'videos'])}, YTI-A {int(_hier.loc[1,'levels_le_log2N'])}/{int(_hier.loc[1,'videos'])}.
        """
        return [
            mo.vstack([mo.md("## Kết quả đã lưu (độ nhạy K, phân cấp) — *saved results, not recomputed*"), mo.md("### Độ nhạy với K (`T08B_ksens.json`)"), _ks.round(2)]),
            mo.vstack([_fig]),
            mo.vstack([mo.md("### Thống kê phân cấp Alg. 1 (`T08B_hierarchy_stats.json`)"), _hier.round(3)]),
            mo.vstack([mo.md("### Độ trễ thời gian của cạnh 1-NN ở P₁ (`T08B_lag_stats.json`)"), _lag.round(3)]),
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
def _(PREVIEW, average_k, load_dataset, mo, remove_background):
    def _native():  # guarded: skipped in the browser preview
        he = load_dataset("Hollywood_extended")
        yti = remove_background(load_dataset("YTI"), 0.75, "-1", 42)
        K_YTI = average_k(yti)
        return (K_YTI, he, yti, None,)
    _res = None if PREVIEW else _native()
    K_YTI, he, yti = (None,) * 3 if _res is None else _res[:3]
    return (K_YTI, he, yti)


@app.cell
def _(PREVIEW, K_YTI, OUT, he, run_suite, yti):
    def _native():  # guarded: skipped in the browser preview
        summ_rows = []
        for _d in (-2, -1, 0, 1, 2, 4):
            _kt = {a: max(1, k + _d) for a, k in K_YTI.items()}
            _s, _ = run_suite("T08B", f"YTI-A-d{_d:+d}", yti, [{"method": "twfinch", "k_mode": "avg"}, {"method": "finch", "k_mode": "avg"}],
                              background="-1", out_dir=OUT, k_table=_kt, extra_config={"k_offset": _d})
            summ_rows += [dict(r, dataset="YTI-A", k_offset=_d) for r in _s]
        for _k in (2, 3, 4, 5, 6, 7):
            _s, _ = run_suite("T08B", f"HE-K{_k}", he, [{"method": "twfinch", "k_mode": "avg"}, {"method": "finch", "k_mode": "avg"}],
                              background="bg", out_dir=OUT, k_table={"": _k}, extra_config={"K": _k})
            summ_rows += [dict(r, dataset="HE", k_offset=_k) for r in _s]
        return (summ_rows, None,)
    _res = None if PREVIEW else _native()
    summ_rows = None if _res is None else _res[0]
    return (summ_rows,)


@app.cell
def _(PREVIEW, OUT, pd, save_json, summ_rows):
    def _native():  # guarded: skipped in the browser preview
        ksens = pd.DataFrame(summ_rows)[["dataset", "k_offset", "method", "mof", "mof_macro", "iou", "f1", "nmi", "ari"]]
        save_json(ksens.to_dict("records"), OUT / "T08B_ksens.json")
        _disp = ksens.round(2)
        return (ksens, _disp,)
    _res = None if PREVIEW else _native()
    ksens = None if _res is None else _res[0]
    None if _res is None else _res[-1]
    return (ksens,)


@app.cell
def _(PREVIEW, ksens):
    def _native():  # guarded: skipped in the browser preview
        import matplotlib.pyplot as plt

        fig, _ax = plt.subplots(1, 2, figsize=(9, 3))
        for _a, _ds in zip(_ax, ("YTI-A", "HE")):
            for _m, _c in (("twfinch", "#4C72B0"), ("finch", "#DD8452")):
                _d = ksens[(ksens.dataset == _ds) & (ksens.method == _m)].sort_values("k_offset")
                _a.plot(_d.k_offset, _d.mof, "o-", color=_c, label=_m)
            _a.set_title(_ds + (": δ = K − K_chuẩn" if _ds == "YTI-A" else ": K"), fontsize=9)
            _a.set_ylabel("MoF (%)"); _a.legend(fontsize=8)
        fig.tight_layout()
        _disp = fig
        return (_disp,)
    _res = None if PREVIEW else _native()
    None if _res is None else _res[-1]
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Thống kê phân cấp (Alg. 1)
    """)
    return


@app.cell
def _(PREVIEW, K_YTI, he, math, np, OUT, pd, save_json, tw_finch_hierarchy, yti):
    def _native():  # guarded: skipped in the browser preview
        stat_rows = []
        for _name, _vs in (("HE", he), ("YTI-A", yti)):
            _n, _p1, _lv, _ok_half, _ok_log, _mono = [], [], [], 0, 0, 0
            for _v in _vs:
                _parts, _c = tw_finch_hierarchy(_v["X"])
                _N = len(_v["X"])
                _n.append(_N); _p1.append(_c[0]); _lv.append(len(_c))
                _ok_half += all(b <= a // 2 for a, b in zip(_c, _c[1:])) and _c[0] <= _N // 2
                _ok_log += len(_c) <= math.ceil(math.log2(_N))
                _mono += all(a > b for a, b in zip(_c, _c[1:]))
            stat_rows.append({"dataset": _name, "videos": len(_vs), "N_mean": float(np.mean(_n)), "P1_mean": float(np.mean(_p1)),
                              "P1_over_N": float(np.mean(np.array(_p1) / np.array(_n))), "levels_mean": float(np.mean(_lv)),
                              "levels_max": int(max(_lv)), "halving_ok": int(_ok_half), "levels_le_log2N": int(_ok_log), "strictly_decreasing": int(_mono)})
        hier = pd.DataFrame(stat_rows)
        save_json(stat_rows, OUT / "T08B_hierarchy_stats.json")
        _disp = hier.round(3)
        return (hier, _disp,)
    _res = None if PREVIEW else _native()
    hier = None if _res is None else _res[0]
    None if _res is None else _res[-1]
    return (hier,)


@app.cell
def _(mo):
    mo.md(r"""
    ## Khoảng cách thời gian của các cạnh 1-NN ở mức P₁

    Với W = G_f · G_t^α, frame j ở độ trễ Δ = |i − j| thắng frame kề i ± 1 khi
    G_f(i,j) < G_f(i,i±1) / Δ^α. Tức là một frame xa chỉ được nối khi giống i hơn frame kề ít nhất Δ^α lần.
    Ô dưới đo tỉ lệ cạnh 1-NN (trước khi đối xứng hoá) có độ trễ 1, ≤ 5 và trung vị độ trễ theo α.
    """)
    return


@app.cell
def _(PREVIEW, OUT, he, np, pd, save_json, tw_first_neighbor_graph, yti):
    def _native():  # guarded: skipped in the browser preview
        lag_rows = []
        for _name, _vs in (("HE (150 video đầu)", he[:150]), ("YTI-A", yti)):
            for _a in (0, 0.5, 1, 2):
                _lags = []
                for _v in _vs:
                    _N = len(_v["X"])
                    _r, _c, _w = tw_first_neighbor_graph(_v["X"], np.arange(1, _N + 1, dtype=float), _N, _a)
                    _lags.append(np.abs(_r - _c))
                _l = np.concatenate(_lags)
                lag_rows.append({"dataset": _name, "alpha": _a, "edges": int(len(_l)), "frac_lag1": float((_l == 1).mean()),
                                 "frac_lag_le5": float((_l <= 5).mean()), "median_lag": float(np.median(_l))})
        lag_df = pd.DataFrame(lag_rows)
        save_json(lag_rows, OUT / "T08B_lag_stats.json")
        _disp = lag_df.round(3)
        return (lag_df, _disp,)
    _res = None if PREVIEW else _native()
    lag_df = None if _res is None else _res[0]
    None if _res is None else _res[-1]
    return (lag_df,)


@app.cell
def _(PREVIEW, hier, ksens, mo):
    def _native():  # guarded: skipped in the browser preview
        _y = ksens[ksens.dataset == "YTI-A"].pivot(index="k_offset", columns="method", values="mof")
        _h = ksens[ksens.dataset == "HE"].pivot(index="k_offset", columns="method", values="mof")
        _disp = mo.md(f"""
        ## Diễn giải

        - **YTI-A:** MoF của TW-FINCH / FINCH ở δ = 0 là {_y.loc[0,'twfinch']:.1f} / {_y.loc[0,'finch']:.1f}; ở δ = +4 là
          {_y.loc[4,'twfinch']:.1f} / {_y.loc[4,'finch']:.1f}. Khi K lớn hơn số hành động thật, mỗi phương pháp chia nhỏ hơn.
        - **HE:** MoF của TW-FINCH / FINCH ở K = 3 là {_h.loc[3,'twfinch']:.1f} / {_h.loc[3,'finch']:.1f}; ở K = 7 là
          {_h.loc[7,'twfinch']:.1f} / {_h.loc[7,'finch']:.1f}.
        - **Phân cấp:** số video thoả giới hạn giảm một nửa mỗi mức: HE {int(hier.loc[0,'halving_ok'])}/{int(hier.loc[0,'videos'])},
          YTI-A {int(hier.loc[1,'halving_ok'])}/{int(hier.loc[1,'videos'])}; số mức ≤ ⌈log₂N⌉: HE {int(hier.loc[0,'levels_le_log2N'])}/{int(hier.loc[0,'videos'])},
          YTI-A {int(hier.loc[1,'levels_le_log2N'])}/{int(hier.loc[1,'videos'])}.
        """)
        return (_disp,)
    _res = None if PREVIEW else _native()
    None if _res is None else _res[-1]
    return


if __name__ == "__main__":
    app.run()
