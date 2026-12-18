"""Tests for baselines and helpers in src/utils.py."""
import numpy as np
import pytest

from src.utils import equal_split, rel_gap, round_half_up, run_finch, run_kmeans, run_twfinch


def test_equal_split():
    assert list(equal_split(6, 3)) == [0, 0, 1, 1, 2, 2]
    lab = equal_split(10, 3)
    assert lab.max() == 2 and np.all(np.diff(lab) >= 0)
    assert list(equal_split(3, 3)) == [0, 1, 2]


def test_round_half_up_and_gap():
    assert [round_half_up(x) for x in (2.5, 3.5, 2.49, 0.5)] == [3, 4, 2, 1]
    a, r, why = rel_gap(55.0, 50.0)
    assert a == 5 and r == pytest.approx(10.0) and why == ""
    assert rel_gap(1.0, 0)[1] is None


def test_baselines_return_k_clusters():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(m, 0.2, (30, 4)) for m in (0, 2, 4)])
    assert len(np.unique(run_kmeans(X, 3, 42))) == 3
    assert len(np.unique(run_finch(X, 3))) == 3
    assert run_twfinch(X, 3).labels.max() == 2
