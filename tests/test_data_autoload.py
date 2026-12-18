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
