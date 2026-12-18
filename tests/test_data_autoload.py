"""src.data.ensure_dataset: cache hit, offline refusal and unknown names (no network used)."""
import pytest

import src.data as D


def test_cache_hit_returns_path(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "PROC", tmp_path)
    (tmp_path / "gesture.npz").write_bytes(b"x")
    assert D.ensure_dataset("gesture") == tmp_path / "gesture.npz"


def test_offline_refuses_when_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "PROC", tmp_path)
    monkeypatch.setenv("TWFINCH_AUTO_DOWNLOAD", "0")
    with pytest.raises(FileNotFoundError):
        D.ensure_dataset("YTI")


def test_unknown_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "PROC", tmp_path)
    with pytest.raises(KeyError):
        D.ensure_dataset("nope")


# ------------------------------------------------------------ browser (WebAssembly) compatibility
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def test_repo_gesture_csvs_match_embedded_checksums():
    for vid, want in D.GESTURE_SHA256.items():
        assert hashlib.sha256((ROOT / "data" / "gesture" / f"{vid}_raw.csv").read_bytes()).hexdigest() == want


def test_wasm_gesture_load_without_subprocess(tmp_path, monkeypatch):
    import src.experiments as E

    monkeypatch.setattr(D, "PROC", tmp_path)
    monkeypatch.setattr(D, "IS_WASM", True)
    monkeypatch.setattr(D, "_MEM", {})

    def boom(*a, **k):  # Emscripten raises OSError(138) here
        raise OSError(138, "emscripten does not support processes")

    monkeypatch.setattr(subprocess, "run", boom)
    vids = E.load_dataset("gesture")
    assert [v["video"] for v in vids] == ["a1", "a2", "a3", "b1", "b3", "c1", "c3"]
    assert sum(len(v["y"]) for v in vids) == 9901 and vids[0]["X"].dtype == np.float64 and vids[0]["X"].shape[1] == 18
    assert not (tmp_path / "gesture.npz").exists()  # no compressed .npz round trip in the browser
    man = json.loads((tmp_path / "gesture_manifest.json").read_text(encoding="utf-8"))
    assert [m["canonicalized_rows"] for m in man["videos"]] == [[], [], [], [324], [], [], []]
    native = ROOT / "data" / "processed" / "gesture.npz"
    if native.exists():  # identical to the natively cached dataset
        monkeypatch.setattr(D, "IS_WASM", False)
        monkeypatch.setattr(D, "PROC", ROOT / "data" / "processed")
        monkeypatch.setattr(E, "PROC", ROOT / "data" / "processed")
        ref = E.load_dataset("gesture")
        assert len(ref) == len(vids)
        for r, m in zip(ref, vids):
            assert r["video"] == m["video"] and np.array_equal(r["X"], m["X"]) and np.array_equal(r["y"], m["y"])


def test_wasm_cache_equals_native_cache(tmp_path):
    native = ROOT / "data" / "processed" / "gesture.npz"
    if not native.exists():
        pytest.skip("native cache not built on this machine")
    texts = {v: (ROOT / "data" / "gesture" / f"{v}_raw.csv").read_bytes().decode("utf-8") for v in D.GESTURE_SHA256}
    mine = np.load(D.build_gesture_cache(texts, tmp_path), allow_pickle=False)
    ref = np.load(native, allow_pickle=False)
    assert sorted(mine.files) == sorted(ref.files)
    assert all(np.array_equal(mine[k], ref[k]) for k in ref.files)


def test_wasm_large_datasets_refuse_clearly(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "PROC", tmp_path)
    monkeypatch.setattr(D, "IS_WASM", True)
    with pytest.raises(D.BrowserUnsupportedError, match="4 GB"):
        D.browser_dataset("YTI")
    with pytest.raises(D.BrowserUnsupportedError, match="4 GB"):
        __import__("src.experiments", fromlist=["x"]).load_dataset("Hollywood_extended")


def test_tampered_gesture_text_rejected():
    text = (ROOT / "data" / "gesture" / "a1_raw.csv").read_bytes().decode("utf-8")
    assert D._verified("a1", text) == text
    assert D._verified("a1", text.lstrip("\ufeff")) == text.lstrip("\ufeff")  # BOM-stripped XHR text is accepted
    with pytest.raises(ValueError):
        D._verified("a1", text.replace("1.", "2.", 1))


def test_run_suite_skips_author_comparator_in_browser(tmp_path, monkeypatch):
    import src.experiments as E

    monkeypatch.setenv("TWF_NO_WANDB", "1")
    monkeypatch.setattr(E.sys, "platform", "emscripten")
    rng = np.random.default_rng(0)
    vids = [{"video": "v", "activity": "a", "X": rng.normal(size=(30, 4)), "y": np.repeat([0, 1, 2], 10)}]
    s, _ = E.run_suite("TX", "TST", vids, [{"method": "twfinch", "k_mode": "avg"},
                                           {"method": "twfinch", "k_mode": "avg", "author": True}],
                       background=None, out_dir=tmp_path, k_table={"a": 3})
    assert [x["method"] for x in s] == ["twfinch"]
