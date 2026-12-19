"""Browser (WebAssembly) saved-result preview for notebooks 01, 02, 03 and 05.

The preview must render committed results without loading the 4 GB datasets, without writing any
result file and without raising. It is exercised natively through ``TWFINCH_BROWSER_PREVIEW=1``.
"""
import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import preview  # noqa: E402

LARGE = ("01_hollywood", "02_yti", "03_ablation", "05_k_sensitivity")
DATA_VARS = {"videos", "full", "filt", "he", "yti"}


def test_is_preview_env_switch(monkeypatch):
    monkeypatch.delenv("TWFINCH_BROWSER_PREVIEW", raising=False)
    assert preview.is_preview() is False
    monkeypatch.setenv("TWFINCH_BROWSER_PREVIEW", "1")
    assert preview.is_preview() is True


def test_is_preview_under_emscripten(monkeypatch):
    monkeypatch.delenv("TWFINCH_BROWSER_PREVIEW", raising=False)
    monkeypatch.setattr(sys, "platform", "emscripten")
    assert preview.is_preview() is True


def test_loaders_read_committed_results():
    df = preview.csv("results/T06_hollywood/T06_HE_summary.csv")
    assert len(df) == 12 and {"mof", "iou", "name"} <= set(df.columns)
    j = preview.jsn("results/T06_hollywood/T06_author_agreement.json")
    assert j["videos"] == 937
    html = preview.image_html("results/T06_hollywood/timeline_0029.all.png")
    assert html.startswith("<img src=\"data:image/png;base64,")


def test_missing_file_fails_loudly_outside_the_browser():
    with pytest.raises(FileNotFoundError):
        preview.read_text("results/does_not_exist.csv")


def _results_digest() -> str:
    h = hashlib.sha256()
    for p in sorted((ROOT / "results").rglob("*")):
        if p.is_file():
            h.update(p.relative_to(ROOT).as_posix().encode())
            h.update(p.read_bytes())
    return h.hexdigest()


@pytest.mark.parametrize("name", LARGE)
def test_notebook_renders_saved_results_without_data(name, monkeypatch):
    monkeypatch.setenv("TWFINCH_BROWSER_PREVIEW", "1")
    monkeypatch.setenv("WANDB_MODE", "disabled")
    before = _results_digest()
    spec = importlib.util.spec_from_file_location(f"nb_{name}", ROOT / "notebooks" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    outputs, defs = mod.app.run()
    # native-only cells must still define their outputs (as None) so that Run All and single-cell
    # execution never hit an undefined name; none of them may hold real data in preview mode
    assert all(defs[v] is None for v in DATA_VARS & set(defs)), "preview must not load the datasets"
    assert defs["PREVIEW"] is True
    rendered = " ".join(str(getattr(o, "text", o)) for o in outputs if o is not None)
    assert "previously computed results" in rendered or "kết quả đã tính sẵn" in rendered
    assert _results_digest() == before, "preview must not write results"


def test_notebook_04_does_not_use_preview_mode():
    src = (ROOT / "notebooks" / "04_gesture.py").read_text(encoding="utf-8")
    assert "src.preview" not in src and "is_preview" not in src


def test_image_is_linked_not_embedded_in_the_browser(monkeypatch):
    """The browser's mounted copy of a PNG is text-decoded (corrupted), so images must be linked."""
    monkeypatch.setattr(sys, "platform", "emscripten")
    html = preview.image_html("results/T06_hollywood/timeline_0029.all.png")
    assert f'src="{preview.REPO_RAW}/results/T06_hollywood/timeline_0029.all.png"' in html
    assert "base64" not in html


@pytest.mark.parametrize("name", LARGE)
def test_every_cell_definition_exists_in_preview_mode(name, monkeypatch):
    """No cell may leave a name undefined: that caused NameError on Run All and single-cell runs."""
    monkeypatch.setenv("TWFINCH_BROWSER_PREVIEW", "1")
    spec = importlib.util.spec_from_file_location(f"nbg_{name}", ROOT / "notebooks" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _, defs = mod.app.run()
    cells = [c for c in mod.app._cell_manager.cells() if c is not None]
    declared = set().union(*(c.defs for c in cells))
    referenced = set().union(*(c.refs for c in cells)) & declared
    assert len(cells) >= 13 and referenced
    missing = {d for d in declared if d not in defs}
    assert not missing, f"undefined in preview mode: {sorted(missing)}"


@pytest.mark.parametrize("name", LARGE)
def test_native_cells_are_guarded(name):
    """Native cells are guarded by PREVIEW; mo.stop would leave their names undefined."""
    src = (ROOT / "notebooks" / f"{name}.py").read_text(encoding="utf-8")
    assert "mo.stop(" not in src
    assert src.count("def _native():") == src.count("_res = None if PREVIEW else _native()") >= 7
