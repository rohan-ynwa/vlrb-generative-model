import numpy as np

from context_study.data import Rows
from context_study.prefix_check import known_prefix


def test_known_prefix_checks_layout_and_upstream_but_ignores_target_and_suffix():
    x = np.array([
        [1, 2, 3, 4, 5, 6],
        [1, 2, 3, 4, 8, 9],    # unseen third token, seen prefix for j=3
        [1, 2, 3, 4, 5, 9],    # unseen last token, seen prefix for j=4
        [1, 2, 3, 4, 5, -1],   # k differs
        [-1, 2, 3, 4, 5, 6],   # NT missing
        [1, 9, 3, 4, 5, 6],    # LRR1 differs
        [1, 2, 9, 4, 5, 6],    # same predecessor at j=3 but earlier token differs
    ], dtype=np.int32)
    d = Rows(x, np.array([4, 4, 4, 3, 4, 4, 4]), np.array([0] + [1]*6), np.zeros(7, int))
    tr = d.animal == 0
    keys = d.keys(~tr, tr)
    idx = known_prefix(d, tr, keys)
    assert list(zip(keys["row"][idx], keys["j"][idx])) == [(1, 3), (2, 3), (2, 4)]
