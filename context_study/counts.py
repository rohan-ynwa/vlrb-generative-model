"""Fit count comparators and check split and target alignment against the local audit."""

import argparse
import json
from pathlib import Path

import numpy as np

from .data import FOLDS, digest, load, save_json, support

GRID = (
    0.3,
    1.0,
    3.0,
    10.0,
    30.0,
    100.0,
    300.0,
    1000.0,
    3000.0,
    10000.0,
    100000.0,
    np.inf,
)
NAMES = ("pooled_prev", "layout_pos_prev", "prev2", "prev3")


def lookup(observed, query):
    values, counts = np.unique(observed, return_counts=True)
    i = np.minimum(np.searchsorted(values, query), len(values) - 1)
    return counts[i] * (values[i] == query)


def tables(rows, train, test, n_types):
    r, j = rows.targets(train | test).T
    idx = j >= 2
    r, j = r[idx], j[idx]
    tr = train[r]
    te = test[r]

    def count(code):
        return lookup(code[tr], code[te])

    # Encode layout and position without consuming any future token identities.
    layout = 2 * rows.k[r] + (rows.x[r, 0] >= 0)
    y = rows.x[r, j + 1]
    prev = rows.x[r, j].astype(np.int64) + 1
    if y.max() >= 4999:
        raise ValueError("Count encoding needs a larger radix")

    def pair(code):
        return count(code * 5000 + y), count(code)

    one = (layout * 16 + j) * 5000 + prev
    two = one * 5000 + np.where(j >= 3, rows.x[r, j - 1] + 1, 0)
    three = two * 5000 + np.where(j >= 4, rows.x[r, j - 2] + 1, 0)
    return (
        j[te],
        (count(y) + 0.1) / (tr.sum() + 0.1 * n_types),
        [pair(x) for x in (prev, one, two, three)],
    )


def blend(p, table, b):
    if np.isinf(b):
        return p
    num, den = table
    return (num + b * p) / (den + b)


def compare(rows, train, keys, private):
    n = len(support(rows, train))
    inner = []
    for val in np.unique(rows.animal[train]):
        tr = train & (rows.animal != val)
        te = rows.animal == val
        if private:
            te &= ~rows.public(tr)
        inner.append(tables(rows, tr, te, n))
    outer = tables(rows, train, ~train, n)
    ids = keys["j"] >= 2
    if not np.array_equal(outer[0], keys["j"][ids]):
        raise ValueError("Misaligned count rows")
    probs = [item[1] for item in inner + [outer]]
    results = {}
    for level, name in enumerate(NAMES):
        start = max(2, level + 1)
        curves = []
        for p, (j, _, tab) in zip(probs, inner):
            curves.append(
                [-np.log2(blend(p, tab[level], b)[j >= start]).mean() for b in GRID]
            )
        b = GRID[np.mean(curves, axis=0).argmin()]
        old = probs[-1]
        probs = [
            blend(p, tab[level], b) for p, (_, _, tab) in zip(probs, inner + [outer])
        ]
        losses = np.full(len(ids), np.nan)
        gains = losses.copy()
        losses[ids] = -np.log2(probs[-1])
        gains[ids] = np.log2(probs[-1] / old)
        use = keys["j"] >= start
        losses[~use] = np.nan
        if private:
            use &= ~keys["public"]
        results[name] = (
            losses,
            {
                "beta": str(b),
                "all": [int(use.sum()), gains[use].mean(), losses[use].mean()],
            },
        )
    return results


def prepare(out, root, audit):
    out.mkdir(parents=True, exist_ok=True)
    protocol = Path(__file__).with_name("protocol.json")
    refs = {
        s: json.loads((audit / f"transfer{s}.json").read_text()) for s in ("", "_all")
    }
    hashes = json.loads((audit / "verification.json").read_text())["hashes"]
    report = {}
    for fold in FOLDS:
        data, train, info = load(fold, root)
        if info["corpus_sha256"] != hashes[f"corpus.{fold}.tsv"]:
            raise ValueError("Corpus changed")
        keys = data.keys(~train, train)
        if not np.isin(keys["truth"], support(data, train)).all():
            raise ValueError("Unseen label")
        info.update(
            output_types=len(support(data, train)),
            targets=len(keys["row"]),
            private_rows=int(((~train) & ~data.public(train)).sum()),
        )
        arrays = keys.copy()
        for suffix in refs:
            result = compare(data, train, keys, private=(suffix == ""))
            meta = {}
            for name, (loss, stats) in result.items():
                ref = refs[suffix][fold][name]
                np.testing.assert_allclose(stats["all"], ref["all"], rtol=0, atol=1e-10)
                if stats["beta"] != ref["beta"]:
                    raise ValueError("Count tuning mismatch")
                arrays[name + suffix] = loss
                meta[name] = stats
            info["count" + suffix] = meta
        np.savez_compressed(out / f"{fold}.npz", **arrays)
        info["table_sha256"] = digest(out / f"{fold}.npz")
        report[fold] = info
        print(fold, info["count"]["prev2"]["all"], flush=True)
    expected = json.loads(protocol.read_text())["expected_private_targets"]
    for j, name in (("3", "prev2"), ("4", "prev3")):
        if sum(r["count"][name]["all"][0] for r in report.values()) != expected[j]:
            raise ValueError("Target totals changed")
    save_json(
        out / "manifest.json",
        {
            "folds": report,
            "protocol": digest(protocol),
            "data_code": digest(Path(__file__).with_name("data.py")),
            "counts_code": digest(Path(__file__)),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--root", type=Path, default=Path("work/vocab6"))
    p.add_argument("--audit", type=Path, default=Path("../referee_audit"))
    a = p.parse_args()
    prepare(a.out, a.root, a.audit)
