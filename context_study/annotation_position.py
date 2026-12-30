"""Split the agreement analysis by whether the predicted start was actually checked."""

import argparse
import json
from pathlib import Path

import numpy as np

from .data import FOLDS, digest, save_json
from .report import KEYS, PROTOCOL, read_seed, summarize


def analyze(root, membership, original):
    config = json.loads(PROTOCOL.read_text())
    counts = Path("work/context_v1/counts")
    manifest = json.loads((counts / "manifest.json").read_text())
    assert manifest["protocol"] == digest(PROTOCOL)
    groups = {}
    for fold in FOLDS:
        meta = manifest["folds"][fold]
        table = counts / (fold + ".npz")
        assert digest(table) == meta["table_sha256"]
        with np.load(table) as scores:
            keys = {k: scores[k] for k in KEYS}
        seeds = [
            read_seed(root / f"study-{fold}-{s}", keys, meta, s, config)[0]
            for s in config["seeds"]
        ]
        eligible = keys["j"] >= 3
        idx = keys["row"][eligible]
        rows = membership[fold + "_row"]
        np.testing.assert_array_equal(rows, np.unique(idx))
        private = ~keys["public"][eligible]
        last = keys["terminal"][eligible]
        for definition, ref in (("near", "all_within_one"), ("exact", "all_exact")):
            agree = membership[fold + "_" + definition][np.searchsorted(rows, idx)]
            expected = original["groups"][ref]["folds"][fold]
            for label, keep in (
                ("all", private),
                ("terminal", private & last),
                ("internal", private & ~last),
            ):
                mask = agree & keep
                g = groups.setdefault(definition + "/" + label, {"n": {}, "gain": {}})
                g["n"][fold] = int(mask.sum())
                assert mask.any()
                for name, a, b in (
                    ("history", "T1", "Tfull"),
                    ("adjacent", "T0", "T1"),
                ):
                    vals = [float((s[a] - s[b])[eligible][mask].mean()) for s in seeds]
                    g["gain"].setdefault(name, {})[fold] = vals
                    if label == "all":
                        assert g["n"][fold] == expected["n"]
                        np.testing.assert_allclose(
                            vals, expected[name], atol=1e-12, rtol=0
                        )
    for label, g in groups.items():
        g["targets"] = sum(g["n"].values())
        g["gain"] = {key: summarize(v) for key, v in g["gain"].items()}
        print(
            label,
            g["targets"],
            {k: (v["mean"], v["positive"]) for k, v in g["gain"].items()},
        )
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("membership", type=Path)
    args = parser.parse_args()
    local = Path(__file__).parent / "local"
    with np.load(args.membership) as flags:
        result = analyze(
            args.root, flags, json.loads((local / "pfam.json").read_text())
        )
    save_json(
        local / "pfam_position.json",
        {
            "post_hoc": True,
            "groups": result,
            "membership_sha256": digest(args.membership),
        },
    )
