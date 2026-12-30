"""Post hoc split by recurrence of the complete input visible to Tfull, before target j."""

import argparse
import json
from pathlib import Path

import numpy as np

from .data import FOLDS, digest, load, save_json
from .report import PROTOCOL, read_seed, summarize


def pack_prefix(x, n):
    dtype = np.dtype((np.void, x.dtype.itemsize * n))
    return np.ascontiguousarray(x[:, :n]).view(dtype).ravel()


def known_prefix(data, train, keys):
    # k and j are visible. NT presence is encoded by the missing marker at x[:,0].
    # Include NT, LRR1 and prior LRRv, never the target or suffix.
    seen = np.zeros(len(keys["j"]), bool)
    for k in np.unique(keys["k"]):
        xtrain = data.x[train & (data.k == k)]
        for j in range(3, k + 1):
            which = (keys["k"] == k) & (keys["j"] == j)
            n = j + 1
            seen[which] = np.isin(
                pack_prefix(data.x[keys["row"][which]], n), pack_prefix(xtrain, n)
            )
    return seen


def audit(root):
    config = json.loads(PROTOCOL.read_text())
    baseline = json.loads((root / "local-paired.json").read_text())
    if baseline["protocol"] != digest(PROTOCOL):
        raise ValueError("Unexpected protocol")
    groups = {}
    for f in FOLDS:
        data, train, meta = load(f)
        keys = data.keys(~train, train)
        seen = known_prefix(data, train, keys)
        valid = keys["j"] >= 3
        if (valid & keys["public"] & ~seen).any():
            raise ValueError("Shared row missing prefix")
        private = valid & ~keys["public"]
        masks = {
            "private": private,
            "private_seen": private & seen,
            "private_new": private & ~seen,
            "shared": valid & keys["public"],
        }
        seeds = [
            read_seed(root / f"study-{f}-{s}", keys, meta, s, config)[0]
            for s in config["seeds"]
        ]
        for name, mask in masks.items():
            row = groups.setdefault(name, {"n": {}, "gain": {}})
            row["n"][f] = int(mask.sum())
            for a, b in [("T0", "T1"), ("T1", "Tfull")]:
                label = a + "-" + b
                vals = [float(np.mean((s[a] - s[b])[mask])) for s in seeds]
                row["gain"].setdefault(label, {})[f] = vals
                if name == "private":
                    ref = baseline["groups"]["private/j3plus"]["gain"][label]
                    np.testing.assert_allclose(
                        vals, ref["paired_seeds"][f], rtol=0, atol=1e-12
                    )
        print(f, {k: g["n"][f] for k, g in groups.items()}, flush=True)
    for name, row in groups.items():
        row["total"] = sum(row["n"].values())
        row["gain"] = {k: summarize(v) for k, v in row["gain"].items()}
        print(
            name,
            row["total"],
            {k: (v["mean"], v["positive"]) for k, v in row["gain"].items()},
        )
    return {"post_hoc": True, "protocol": digest(PROTOCOL), "groups": groups}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    save_json(args.root / "prefix.json", audit(args.root))
