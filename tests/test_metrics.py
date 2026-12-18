"""Tests for src/metrics.py: Hungarian matching, MoF, IoU, F1, NMI, ARI, aggregation."""
import itertools

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from src.metrics import aggregate, contingency, video_metrics


def bf_best_match(y, c):
    """Exhaustive one-to-one assignment (tiny inputs)."""
    g, p = sorted(set(y)), sorted(set(c))
    best = 0
    small, big = (g, p) if len(g) <= len(p) else (p, g)
    for perm in itertools.permutations(big, len(small)):
        pairs = zip(small, perm) if len(g) <= len(p) else zip(perm, small)
        s = sum(int(np.sum((np.asarray(y) == a) & (np.asarray(c) == b))) for a, b in pairs)
        best = max(best, s)
    return best


def test_perfect_and_permutation_invariant():
    y = np.array([0, 0, 1, 1, 2, 2])
    for perm in itertools.permutations([7, 8, 9]):
        m = video_metrics(y, np.array(perm)[y])
        assert m["mof"] == 1 and m["iou"] == 1 and m["f1"] == 1
        assert m["nmi"] == pytest.approx(1) and m["ari"] == pytest.approx(1)


def test_hand_example_iou_f1():
    y = np.array([0, 0, 0, 1, 1, 1])
    c = np.array([5, 5, 6, 6, 6, 6])
    m = video_metrics(y, c)
    # match 0->5 (2), 1->6 (3): mof 5/6
    assert m["mof"] == pytest.approx(5 / 6)
    # IoU class0: 2/3 ; class1: 3/4
    assert m["iou"] == pytest.approx((2 / 3 + 3 / 4) / 2)
    f1_0 = 2 * 1 * (2 / 3) / (1 + 2 / 3)
    f1_1 = 2 * (3 / 4) * 1 / (3 / 4 + 1)
    assert m["f1"] == pytest.approx((f1_0 + f1_1) / 2)


@pytest.mark.parametrize("seed", range(30))
def test_rectangular_hungarian_matches_bruteforce(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(3, 25))
    y = rng.integers(0, rng.integers(1, 5), size=n)
    c = rng.integers(0, rng.integers(1, 6), size=n)
    m = video_metrics(y, c)
    assert m["correct"] == bf_best_match(list(y), list(c))


def test_more_clusters_than_classes_and_unmatched_class():
    y = np.array([0, 0, 1, 1, 2, 2])
    m = video_metrics(y, np.zeros(6, dtype=int))
    assert m["mof"] == pytest.approx(2 / 6)
    assert m["iou"] == pytest.approx((2 / 6 + 0 + 0) / 3)
    m2 = video_metrics(y, np.arange(6))
    assert m2["mof"] == pytest.approx(3 / 6)


def test_background_mask():
    y = np.array([-1, -1, -1, 3, 3, 4])
    c = np.array([0, 0, 0, 1, 1, 2])
    m = video_metrics(y, c, background=-1)
    assert m["f1"] == 1 and m["iou_nobg"] == 1 and m["iou"] == 1
    c2 = np.array([0, 0, 1, 1, 1, 2])
    m2 = video_metrics(y, c2, background=-1)
    assert m2["iou"] < 1 and m2["f1"] < 1
    assert m2["f1"] == pytest.approx(np.mean([2 * (2 / 3) * 1 / (2 / 3 + 1), 1.0]))


def test_aggregate_frame_weighted_vs_macro():
    r1 = video_metrics(np.array([0, 0, 0, 0]), np.array([0, 0, 0, 0]))
    r2 = video_metrics(np.array([0, 1]), np.array([0, 0]))
    a = aggregate([r1, r2])
    assert a["mof"] == pytest.approx(5 / 6) and a["mof_macro"] == pytest.approx(0.75)
    assert a["n_videos"] == 2 and a["n_frames"] == 6


def test_contingency_shape_errors():
    with pytest.raises(ValueError):
        contingency([0, 1], [0])
    C, g, p = contingency(["a", "b", "a"], [1, 1, 2])
    assert C.tolist() == [[1, 1], [1, 0]]
