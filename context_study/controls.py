"""Local positive and negative controls for the paired training and scoring path."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .data import MAX_K, Rows, save_json
from .network import evaluate, fit, make_model


def simulated(lag, seed, n=20000):
    rng = np.random.default_rng(seed)
    x = np.full((n, MAX_K + 2), -1, dtype=np.int32)
    x[:, 0] = rng.choice([-1, 2], n)
    x[:, 1] = 3
    x[:, 2] = rng.integers(2, size=n)
    for t in range(3, 6):
        x[:, t] = x[:, t - min(t - 2, lag)] ^ (rng.random(n) < 0.15)
    # Synthetic iid draws with known labels. Do not dedup these or exclude repeats.
    return Rows(x, np.full(n, 4), np.arange(n) % 6, np.zeros(n, dtype=int))


def check(output):
    cfg = {"width": 32, "layers": 2, "heads": 2, "dropout": 0.0}
    opt = {"steps": 150, "batch": 128, "lr": 0.003, "decay": 0.01}
    results = {}
    for lag in (1, 2):
        vals = []
        for seed in range(3):
            data = simulated(lag, seed + 283)
            train = data.animal != 0
            j = data.targets(~train)[:, 1]
            losses = {}
            for arm in ("T1", "Tfull"):
                model = make_model(data, train, arm, cfg, seed, "cpu")
                fit(model, data, train, seed, **opt)
                losses[arm] = evaluate(model, data, ~train, 512)[j >= 3].mean()
            vals.append({**losses, "gain": losses["T1"] - losses["Tfull"]})
            print(lag, seed, vals[-1], flush=True)
        results[str(lag)] = {
            "seeds": vals,
            "mean_gain": np.mean([v["gain"] for v in vals]),
        }
    passed = abs(results["1"]["mean_gain"]) < 0.02 and results["2"]["mean_gain"] > 0.10
    save_json(
        output,
        {
            "network": cfg,
            "optimizer": opt,
            "rows": 20000,
            "torch": torch.__version__,
            "results": results,
            "passed": bool(passed),
        },
    )
    if not passed:
        raise RuntimeError("Control failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    check(p.parse_args().output)
