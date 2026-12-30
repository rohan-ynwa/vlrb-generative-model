import numpy as np

from referee_audit.association import join_edges


def test_relink_preserves_each_adjacent_table():
    rows = np.array([[1, 2, 3, 4], [5, 2, 6, 7], [1, 8, 3, 9], [5, 8, 6, 4]])
    linked = join_edges(rows, np.random.default_rng(3))
    assert not np.array_equal(linked, rows)
    for i in range(3):
        expected = sorted(zip(rows[:, i], rows[:, i + 1]))
        assert sorted(zip(linked[:, i], linked[:, i + 1])) == expected
