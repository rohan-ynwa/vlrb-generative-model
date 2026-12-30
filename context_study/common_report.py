"""Recompute the six-fold estimates with a single variable-repeat threshold."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .common_cohort import changes, identify, subset_masks
from .common_vocab import COUNTS, DATA, FOLD, HERE, ORIGINAL, PLAN, SOURCE, WORK
from .data import FOLDS, digest, save_json
from .report import KEYS, PROTOCOL, read_seed, summarize
from .verify_study import check_bundle

CONFIG = json.loads(PROTOCOL.read_text())
SEEDS = CONFIG["seeds"]
C_ARMS = ("C0", "C1", "C2", "Cfull")
CONTRASTS = [
    ("T0", "T1"),
    ("T1", "Tfull"),
    ("C0", "C1"),
    ("C1", "Cfull"),
    ("C1", "C2"),
    ("C1", "T1"),
]


def metrics(losses, indices):
    means = {k: np.mean(v[:, indices], axis=1) for k, v in losses.items()}
    if any(not np.isfinite(v).all() for v in means.values()):
        raise ValueError("Nonfinite score on eligible targets")
    gains = {f"{a}-{b}": (means[a] - means[b]).tolist() for a, b in CONTRASTS}
    return {
        "n": len(indices),
        "loss": {k: v.tolist() for k, v in means.items()},
        "gain": gains,
    }


def reduce_group(records):
    # Each animal gets weight 1/6, regardless of its target count.
    assert set(records) == set(FOLDS)
    result = {
        "n": sum(r["n"] for r in records.values()),
        "folds": records,
        "gain": {},
        "loss": {},
    }
    threshold = -math.log2(1 - CONFIG["practical_perplexity_reduction"])
    for name in next(iter(records.values()))["loss"]:
        result["loss"][name] = float(
            np.mean([r["loss"][name] for r in records.values()])
        )
    for a, b in CONTRASTS:
        k = f"{a}-{b}"
        values = {f: records[f]["gain"][k] for f in FOLDS}
        if a.startswith("C") and b.startswith("C"):
            points = {f: v[0] for f, v in values.items()}
            assert all(len(v) == 1 for v in values.values())
            stats = {
                "animal_means": points,
                "mean": np.mean(list(points.values())),
                "positive": sum(v > 0 for v in points.values()),
                "leave_out": {
                    f: np.mean([x for other, x in points.items() if other != f])
                    for f in points
                },
            }
        else:
            stats = summarize(values)
            seed_means = np.mean(list(values.values()), axis=0)
            stats.update(
                seed_means=seed_means.tolist(), seed_sd=float(seed_means.std(ddof=1))
            )
        stats["passes"] = bool(
            stats["mean"] > threshold
            and stats["positive"] >= 5
            and min(stats["leave_out"].values()) > 0
        )
        result["gain"][k] = stats
    return result


def read_fold(folder, refroot, fold, counts):
    ref = json.loads((refroot / "manifest.json").read_text())["folds"][fold]
    with np.load(refroot / f"{fold}.npz") as src:
        keys = {k: src[k] for k in KEYS}
    fits = []
    for seed in SEEDS:
        bundle = folder / f"study-{fold}-{seed}"
        check_bundle(bundle, refroot, fold, seed)
        score, _ = read_seed(bundle, keys, ref, seed, CONFIG)
        fits.append(score)
    losses = {k: np.stack([s[k] for s in fits]) for k in CONFIG["arms"]}
    with np.load(counts) as table:
        losses.update({k: table[k][None, :] for k in C_ARMS})
        if "seen" in table:
            keys.update(seen=table["seen"], unknown=table["unknown"])
    return keys, losses


def compare_rows(original, keys, scores, cohort):
    paired = WORK / "paired_rows.npz"
    old, losses = read_fold(original, ORIGINAL, FOLD, paired)
    moves, pairs = changes(
        identify(SOURCE, FOLD, old), identify(DATA, FOLD, keys), old, keys
    )
    with np.load(paired) as table:
        np.testing.assert_array_equal(table["pairs"], pairs)
    assert moves == cohort["transitions"] and len(pairs) == moves["private_to_private"]
    old_primary = np.flatnonzero((old["j"] >= 3) & ~old["public"])
    new_primary = np.flatnonzero((keys["j"] >= 3) & ~keys["public"])
    baseline = metrics(losses, old_primary)
    return {
        "original": baseline,
        "common": metrics(scores, new_primary),
        "same_read_original": metrics(losses, pairs[:, 0]),
        "same_read_common": metrics(scores, pairs[:, 1]),
        "only_original": metrics(losses, np.setdiff1d(old_primary, pairs[:, 0])),
        "only_common": metrics(scores, np.setdiff1d(new_primary, pairs[:, 1])),
    }


def collect(original):
    inputs = json.loads((WORK / "inputs.json").read_text())
    assert inputs["plan"] == digest(HERE / "common_plan.json")
    assert inputs["original_corpus"] == digest(SOURCE / f"corpus.{FOLD}.tsv")
    cohorts = json.loads((WORK / "cohort.json").read_text())
    primary = json.loads((HERE / "local/paired.json").read_text())["groups"][
        "private/j3plus"
    ]
    counts = json.loads((HERE / "local/matched_counts.json").read_text())["groups"][
        "private/j3plus"
    ]
    grouped = {}
    bundles = {}
    for fold in FOLDS:
        root = WORK / "out" if fold == FOLD else original
        info = cohorts[fold]
        path = WORK / f"counts-{fold}.npz"
        assert digest(path) == info["file_sha"]
        for name, field in [("corpus", "corpus_sha256"), ("voc", "vocabulary_sha256")]:
            assert digest(DATA / f"{name}.{fold}.tsv") == info["meta"][field]
        keys, scores = read_fold(root, COUNTS, fold, path)
        bundles[fold] = [digest(root / f"study-{fold}-{s}/SHA256SUMS") for s in SEEDS]
        for group, mask in subset_masks(keys, keys["seen"]).items():
            indices = np.flatnonzero(mask)
            assert len(indices) == info["groups"][group]["targets"]
            grouped.setdefault(group, {})[fold] = metrics(scores, indices)
        row = grouped["primary"][fold]
        for k, v in info["loss"].items():
            np.testing.assert_allclose(row["loss"][k], [v], rtol=0, atol=1e-12)
        if fold == FOLD:
            intersection = compare_rows(original, keys, scores, info)
            row = intersection["original"]
        assert primary["targets"][fold] == row["n"]
        for k in ["T0-T1", "T1-Tfull"]:
            np.testing.assert_allclose(
                row["gain"][k],
                primary["gain"][k]["paired_seeds"][fold],
                rtol=0,
                atol=1e-12,
            )
        for k in ["C0-C1", "C1-Cfull"]:
            np.testing.assert_allclose(
                row["gain"][k], [counts["gain"][k][fold]], rtol=0, atol=1e-12
            )
    groups = {k: reduce_group(v) for k, v in grouped.items()}
    assert (
        groups["primary"]["n"]
        == groups["private_new"]["n"] + groups["private_seen"]["n"]
    )
    assert groups["primary"]["n"] + groups["shared"]["n"] == groups["all"]["n"]
    return {
        "sensitivity": PLAN,
        "inputs": inputs,
        "protocol": digest(PROTOCOL),
        "bundles": bundles,
        "cohorts": cohorts,
        "intersection": intersection,
        "groups": groups,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("original", type=Path)
    report = collect(parser.parse_args().original)
    save_json(HERE / "local/common75.json", report)
    for group, data in report["groups"].items():
        print(
            group,
            data["n"],
            {k: (round(v["mean"], 6), v["positive"]) for k, v in data["gain"].items()},
        )
    for group, data in report["intersection"].items():
        print(
            group,
            data["n"],
            np.mean(data["gain"]["T1-Tfull"]),
            np.mean(data["gain"]["C1-Cfull"]),
        )
