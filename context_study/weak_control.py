"""Binary lag-two alternative near the proposed one-percent perplexity criterion."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .controls import simulated
from .data import save_json
from .network import evaluate, fit, make_model


def entropy(p):
    return -p * math.log2(p) - (1 - p) * math.log2(1 - p)


def law(seed, n=20000):
    data = simulated(1, seed + 283, n)
    x = data.x
    rng = np.random.default_rng(seed + 987)
    flip = 0.15
    conditional = 0.31
    gains = []
    # X1 is fair. With complement symmetry, previous change is independent of the latest bit.
    for j in (4, 5):
        prob = np.where(x[:, j - 1] == x[:, j - 2], 0.15, conditional)
        x[:, j] = x[:, j - 1] ^ (rng.random(n) < prob)
        q = (1 - flip) * 0.15 + flip * conditional
        gains.append(
            entropy(q) - (1 - flip) * entropy(0.15) - flip * entropy(conditional)
        )
        flip = q
    return data, gains


def check(output):
    cfg = {"width": 32, "layers": 2, "heads": 2, "dropout": 0.0}
    opt = {"steps": 150, "batch": 128, "lr": 0.003, "decay": 0.01}
    results = []
    for seed in range(3):
        data, gains = law(seed)
        train = data.animal != 0
        j = data.targets(~train)[:, 1]
        scores = {}
        for arm in ("T1", "Tfull"):
            net = make_model(data, train, arm, cfg, seed, "cpu")
            fit(net, data, train, seed, **opt)
            scores[arm] = evaluate(net, data, ~train, 512)[j >= 3].mean()
        results.append({**scores, "seed": seed, "gain": scores["T1"] - scores["Tfull"]})
    summary = {
        "network": cfg,
        "optimizer": opt,
        "oracle_by_position": gains,
        "oracle_mean": np.mean(gains),
        "results": results,
        "mean_gain": np.mean([v["gain"] for v in results]),
    }
    print(json.dumps(summary, indent=2))
    save_json(output, summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    check(p.parse_args().output)
