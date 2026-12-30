import json
from pathlib import Path

import numpy as np

from .association import count_term


def simulate(exponent, rho, n, R, rng):
    weights = np.arange(1, 380, dtype=float) ** (-exponent)
    weights /= weights.sum()
    vals = []
    for _ in range(R):
        g = rng.integers(2, size=n)
        h = np.where(rng.random(n) < rho, g, 1 - g)
        x = g * 379 + rng.choice(379, size=n, p=weights)
        y = h * 379 + rng.choice(379, size=n, p=weights)
        vals.append(
            count_term(x * 10000 + y)
            - np.mean([count_term(x * 10000 + rng.permutation(y)) for _ in range(5)])
        )
    return {
        "n": n,
        "exponent": exponent,
        "rho": rho,
        "true_MI": 1 + sum(t * np.log2(t) for t in [rho, 1 - rho] if t),
        "mean": np.mean(vals),
        "sd": np.std(vals, ddof=1),
        "replicates": R,
    }


if __name__ == "__main__":
    rng = np.random.default_rng(3252)
    # Retain the original draw order across sample sizes and label distributions.
    sims = [
        simulate(x, rho, n, 100, rng)
        for n in (1000, 24977)
        for x in (0, 1.4)
        for rho in (0.5, 0.9, 1.0)
    ]
    Path(__file__).with_name("calibration.json").write_text(
        json.dumps({"sim": sims}, indent=1)
    )
