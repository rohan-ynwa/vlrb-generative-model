"""Checks for the variable-repeat sensitivity analysis."""

import numpy as np
import pytest

from context_study.common_cohort import changes, subset_masks
from context_study.common_report import metrics, reduce_group
from context_study.common_vocab import make_vocab
from context_study.data import FOLDS


def test_relabel_preserves_other_slots_and_unknown():
    rows = [
        ["0", "LRR1", "X", "1"],
        ["1", "LRRv", "A", "1"],
        ["2", "loop", "Y", "1"],
        ["3", "OOV", "", "0"],
    ]
    vocab, translation, assign = make_vocab(["AAAA", "AABB"], 0.75, rows)
    assert assign("AAAA") != assign("AABB")
    assert assign("AAAC") == assign("AAAA")
    assert assign("ZZZZ") == translation["3"]
    assert assign("AAA") == translation["3"]
    for old in ("0", "2", "3"):
        assert vocab[translation[old]][1:] == rows[int(old)][1:]


def test_positions_matched_by_read_not_row_or_label():
    a = {("r", 2): 0, ("a", 3): 1, ("b", 3): 2, ("b", 4): 3, ("d", 3): 4}
    b = {("b", 3): 0, ("c", 3): 1, ("d", 3): 2, ("r", 2): 3, ("a", 3): 4}
    old = {"public": np.array([False, True, False, False, False])}
    new = {"public": np.array([False, False, True, False, False])}
    moves, pairs = changes(a, b, old, new)
    assert moves == {
        "private_to_private": 1,
        "absent_to_private": 1,
        "private_to_absent": 1,
        "shared_to_private": 1,
        "private_to_shared": 1,
    }
    np.testing.assert_array_equal(pairs, [[2, 0]])


def test_shared_strings_imply_a_seen_prefix():
    data = {
        "j": np.array([2, 3, 4, 3]),
        "public": np.array([False, True, False, False]),
        "k": np.array([4] * 4),
        "terminal": np.array([False, False, True, False]),
    }
    masks = subset_masks(data, np.array([False, True, True, False]))
    assert masks["primary"].sum() == 2
    assert masks["private_new"].sum() == masks["private_seen"].sum() == 1
    with pytest.raises(AssertionError):
        subset_masks(data, np.zeros(4, dtype=bool))


def test_seed_sd_and_equal_animal_weights():
    folds = {}
    for i, f in enumerate(FOLDS):
        n = 500 if i == 5 else 1
        a = np.ones((3, n))
        b = np.ones((1, n))
        delta = np.array([1.0, 2.0, 3.0])[:, None] + i
        scores = {
            "T0": a + delta + 2,
            "T1": a + delta,
            "Tfull": a,
            "C0": b + 3,
            "C1": b + 0.001,
            "C2": b,
            "Cfull": b,
        }
        folds[f] = metrics(scores, np.arange(n))
    result = reduce_group(folds)
    assert result["n"] == 505
    np.testing.assert_allclose(
        result["gain"]["T1-Tfull"]["seed_means"], [3.5, 4.5, 5.5]
    )
    assert result["gain"]["T1-Tfull"]["seed_sd"] == pytest.approx(1.0)
    assert result["gain"]["T1-Tfull"]["passes"]
    assert not result["gain"]["C1-Cfull"]["passes"]
    assert result["gain"]["C1-Cfull"]["mean"] == pytest.approx(0.001)
    assert "seed_sd" not in result["gain"]["C1-Cfull"]
