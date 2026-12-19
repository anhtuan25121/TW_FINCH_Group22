"""Saved-result preview helpers for the browser (WebAssembly) build of the notebooks.

Hollywood Extended and YTI need the authors' multi-gigabyte archives and hours of computation, so
notebooks 01, 02, 03 and 05 cannot recompute their experiments inside a browser tab. In that case
they render the **previously computed** tables and figures that are committed under ``results/``.
Nothing here recomputes an experiment, and nothing here touches the clustering model or metrics.

The preview is switched on when running under Emscripten/Pyodide, or when the environment variable
``TWFINCH_BROWSER_PREVIEW=1`` is set (used to test the preview path natively). The native
experiment path is unchanged.
"""
from __future__ import annotations

import base64
import io
import json
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from src.data import REPO_RAW

ROOT = Path(__file__).resolve().parent.parent


def is_preview() -> bool:
    """Whether the notebook should render saved results instead of recomputing.

    Returns:
        True under WebAssembly/Pyodide, or when ``TWFINCH_BROWSER_PREVIEW=1``.
    """
    return sys.platform == "emscripten" or os.environ.get("TWFINCH_BROWSER_PREVIEW") == "1"


def read_text(rel: str) -> str:
    """Read a committed result file, from disk if present, otherwise from the public repository.

    Args:
        rel: POSIX path relative to the repository root, for example ``results/T06_hollywood/x.csv``.

    Returns:
        The file contents as text.

    Raises:
        FileNotFoundError: Outside the browser when the file is missing.
    """
    local = ROOT / rel
    if local.exists():
        return local.read_text(encoding="utf-8")
    if sys.platform != "emscripten":
        raise FileNotFoundError(rel)
    from pyodide.http import open_url  # type: ignore[import-not-found]

    return open_url(f"{REPO_RAW}/{rel}").read()


def csv(rel: str) -> pd.DataFrame:
    """Load a saved CSV result as a DataFrame.

    Args:
        rel: Repository-relative path of the CSV.

    Returns:
        The parsed table.
    """
    return pd.read_csv(io.StringIO(read_text(rel)))


def jsn(rel: str) -> Any:
    """Load a saved JSON result.

    Args:
        rel: Repository-relative path of the JSON file.

    Returns:
        The parsed JSON value.
    """
    return json.loads(read_text(rel))


def image_html(rel: str) -> str:
    """HTML for a saved figure: embedded when local, linked to the public repository otherwise.

    Args:
        rel: Repository-relative path of the PNG.

    Returns:
        An ``<img>`` element as a string.
    """
    local = ROOT / rel
    # In the browser the mounted copy of a binary file is text-decoded (corrupted): always link instead.
    if local.exists() and sys.platform != "emscripten":
        src = "data:image/png;base64," + base64.b64encode(local.read_bytes()).decode("ascii")
    else:
        src = f"{REPO_RAW}/{rel}"
    return f'<img src="{src}" alt="{Path(rel).name}" style="max-width:100%;height:auto">'


def banner(mo, dataset: str):
    """Callout that labels the page as a saved-result preview.

    Args:
        mo: The ``marimo`` module.
        dataset: Human-readable name of the data that cannot be loaded in the browser.

    Returns:
        A marimo callout element.
    """
    return mo.callout(mo.md(f"""
    **Chế độ xem trước trong trình duyệt (WebAssembly) — kết quả đã tính sẵn, không tính lại.**
    **Browser preview — previously computed results, not recomputed here.**

    {dataset} cần kho dữ liệu của tác giả (≈ 4 GB) và nhiều giờ tính toán, nên thí nghiệm **không được
    chạy lại** trong trình duyệt. Các bảng và hình dưới đây là kết quả **đã được tính sẵn bằng chế độ
    native** và commit trong thư mục `results/` của repo (tải lại từ kho công khai để hiển thị). Những ô
    tính toán gốc của notebook bị bỏ qua có chủ đích. Muốn chạy lại toàn bộ, chạy notebook trên máy
    (xem README, mục *Chế độ chạy của từng notebook*). Notebook 04 (Gesture) là notebook duy nhất
    tính lại thực sự trong trình duyệt.
    """), kind="warn")


def skipped(mo):
    """Message attached to ``mo.stop`` so that skipped native-only cells explain themselves.

    Args:
        mo: The ``marimo`` module.

    Returns:
        A marimo callout element.
    """
    return mo.callout(mo.md(
        "Ô tính toán gốc, **chạy trong chế độ native**. Trong xem trước trình duyệt ô này bị bỏ qua có chủ "
        "đích: kết quả đã lưu được hiển thị ở phần *saved results* phía trên. "
        "*Native-only computation cell, intentionally skipped in the browser preview.*"), kind="neutral")