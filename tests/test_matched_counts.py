from types import SimpleNamespace

import numpy as np
import pytest

from context_study.data import Rows
from context_study.matched_counts import contexts, encode, fit_counts


@pytest.mark.parametrize("position", [2, 3, 4, 5, 6])
def test_count_inputs_have_no_future_labels(position):
    x = np.tile(np.arange(8), (9, 1))
    x[1:, :] += 20 * np.eye(8, dtype=int)
    data = SimpleNamespace(x=x, k=np.full(9, 6))
    levels = dict(contexts(data, np.arange(9), np.full(9, position)))
    for key, history in (("C0", 0), ("prev_both", 1), ("C2", 2), ("Cfull", 6)):
        ids = encode(levels[key])
        visible = set(range(max(2, position + 1 - history), position + 1))
        assert set(np.flatnonzero(ids[1:] != ids[0])) == {0, 1} | visible


def test_outer_rows_cannot_change_count_smoothing():
    rng = np.random.default_rng(4)
    x = rng.integers(3, 9, (300, 7))
    owner = np.arange(300) % 6
    rows = Rows(x, np.full(300, 5), owner, 1 << owner)
    train = owner != 0
    scores, before = fit_counts(rows, train)
    x[~train, 2:] = 4
    _, after = fit_counts(rows, train)
    assert before == after
    np.testing.assert_array_equal(scores["C1"][::4], scores["Cfull"][::4])
    np.testing.assert_array_equal(scores["C2"][1::4], scores["Cfull"][1::4])
