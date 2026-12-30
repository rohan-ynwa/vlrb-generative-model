"""Measure the change in support, and refit smoothed counts for the common threshold."""

import csv
import json
from collections import Counter

import numpy as np

from .common_vocab import COUNTS, DATA, FOLD, HERE, ORIGINAL, SOURCE, WORK
from .data import FOLDS, digest, load, save_json
from .matched_counts import fit_counts
from .prefix_check import known_prefix
from .report import KEYS


def identify(root, fold, keys):
    # Corpus files are grouped by read. The scorer groups by the sorted slot layout
    # and retains the original order within a layout. Check against all label targets.
    from itertools import groupby

    with (root / f"corpus.{fold}.tsv").open() as f:
        next(f)
        rows = []
        for rid, lines in groupby(f, key=lambda s: s.partition("\t")[0]):
            row = [line.rstrip().split("\t") for line in lines]
            if row[0][1] == fold:
                rows.append(
                    (
                        tuple(r[3] for r in row),
                        rid,
                        [int(r[4]) for r in row if r[3] == "LRRv"],
                    )
                )
    result = {}
    for layout, rid, labels in sorted(rows, key=lambda r: r[0]):
        for j, y in enumerate(labels, 1):
            i = len(result)
            assert keys["j"][i] == j and keys["k"][i] == len(labels)
            assert keys["truth"][i] == y and keys["nt"][i] == (layout[0] == "LRR-NT")
            result[(rid, j)] = i
    assert len(result) == len(keys["j"])
    return result


def subset_masks(keys, known):
    test = keys["j"] >= 3
    shared = keys["public"]
    assert not (test & shared & ~known).any()
    return {
        "primary": test & ~shared,
        "private_seen": test & ~shared & known,
        "private_new": test & ~shared & ~known,
        "shared": test & shared,
        "all": test,
        "j4": (keys["j"] >= 4) & ~shared,
        "k4": test & ~shared & (keys["k"] == 4),
        "internal": test & ~shared & ~keys["terminal"],
        "terminal": test & ~shared & keys["terminal"],
    }


def read_order(data_root, table_root, fold):
    data, train, meta = load(fold, data_root)
    ref = json.loads((table_root / "manifest.json").read_text())["folds"][fold]
    assert all(ref[k] == v for k, v in meta.items())
    path = table_root / f"{fold}.npz"
    assert digest(path) == ref["table_sha256"]
    keys = data.keys(~train, train)
    with np.load(path) as f:
        for key in KEYS:
            np.testing.assert_array_equal(keys[key], f[key])
    with (data_root / f"voc.{fold}.tsv").open() as f:
        vocab = list(csv.DictReader(f, delimiter="\t"))
    assert vocab[-1]["slot_type"] == "OOV"
    keys["unknown"] = keys["truth"] == int(vocab[-1]["token_id"])
    keys["seen"] = known_prefix(data, train, keys)
    meta["types"] = sum(x["slot_type"] == "LRRv" for x in vocab)
    return data, train, meta, keys


def score_counts(data, train, keys, table_root, fold):
    valid = keys["j"] >= 2
    losses, params = fit_counts(data, train)
    with np.load(table_root / f"{fold}.npz") as counts:
        np.testing.assert_allclose(
            losses["layout_pos_prev"],
            counts["layout_pos_prev"][valid],
            atol=1e-10,
            rtol=0,
        )
    out = {}
    for k in ("C0", "C1", "C2", "Cfull"):
        v = np.full(len(valid), np.nan)
        v[valid] = losses[k]
        out[k] = v
    return out, params


def describe(keys):
    return {
        k: {
            "targets": int(mask.sum()),
            "rows": len(np.unique(keys["row"][mask])),
            "unknown": int(keys["unknown"][mask].sum()),
        }
        for k, mask in subset_masks(keys, keys["seen"]).items()
    }


def changes(old_index, new_index, old, new):
    table = Counter()
    pairs = []

    def status(mapping, keys, k):
        if k not in mapping:
            return "absent"
        return "shared" if keys["public"][mapping[k]] else "private"

    for k in sorted(old_index.keys() | new_index.keys()):
        if k[1] < 3:
            continue
        a, b = status(old_index, old, k), status(new_index, new, k)
        table[f"{a}_to_{b}"] += 1
        if a == b == "private":
            pairs.append((old_index[k], new_index[k]))
    indices = np.array(pairs, dtype=np.int64).reshape(-1, 2)
    return dict(table), indices


def prepare():
    baseline = json.loads((HERE / "local/matched_counts.json").read_text())
    results = {}
    for fold in (FOLD,) + tuple(f for f in FOLDS if f != FOLD):
        data, train, meta, keys = read_order(DATA, COUNTS, fold)
        scores, params = score_counts(data, train, keys, COUNTS, fold)
        item = {"meta": meta, "params": params, "groups": describe(keys)}
        mask = subset_masks(keys, keys["seen"])["primary"]
        item["loss"] = {k: float(v[mask].mean()) for k, v in scores.items()}
        if fold != FOLD:
            for k, val in item["loss"].items():
                np.testing.assert_allclose(
                    val,
                    baseline["groups"]["private/j3plus"]["loss"][k][fold],
                    rtol=0,
                    atol=1e-12,
                )
        else:
            old_data, ot, old_meta, old = read_order(SOURCE, ORIGINAL, fold)
            old_scores, _ = score_counts(old_data, ot, old, ORIGINAL, fold)
            old_idx = identify(SOURCE, fold, old)
            idx = identify(DATA, fold, keys)
            moves, pairs = changes(old_idx, idx, old, keys)
            item.update(
                original=describe(old), original_meta=old_meta, transitions=moves
            )
            np.savez_compressed(WORK / "paired_rows.npz", pairs=pairs, **old_scores)
        path = WORK / f"counts-{fold}.npz"
        np.savez_compressed(path, seen=keys["seen"], unknown=keys["unknown"], **scores)
        item["file_sha"] = digest(path)
        results[fold] = item
        print(fold, item["groups"]["primary"], item["loss"], flush=True)
    save_json(WORK / "cohort.json", results)


if __name__ == "__main__":
    prepare()
