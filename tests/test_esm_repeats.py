import numpy as np
import pytest

from esm_followup.repeats import paired


def test_seed_variation_is_measured_after_averaging_animals():
    values = np.array(
        [
            [-4, -2, -1, 1, 2, 4],
            [-3, -1, 0, 2, 3, 5],
            [-2, 0, 1, 3, 4, 6],
        ]
    )
    result = paired(values)
    assert result["seed_means"] == {"41": 0.0, "42": 1.0, "43": 2.0}
    assert result["seed_sd"] == 1
    assert result["positive_animals"] == 3
    with pytest.raises(ValueError):
        paired(values[:2])
