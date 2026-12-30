"""Compare recurring label strings with exact amino-acid matches in retained rows."""

import argparse
import gzip
import json
from collections import Counter
from itertools import groupby
from pathlib import Path

import numpy as np

from .data import FOLDS, digest, save_json

HERE = Path(__file__).resolve().parent
MODULES = Path("work/mod_full.tsv.gz")


def records(stream):
    header = next(stream).rstrip().split("\t")
    assert header[:4] == ["read_id", "animal_bc", "slot_index", "slot_type"]
    key = header.index("aa_seq" if "aa_seq" in header else "token_id")
    for rid, lines in groupby(stream, lambda line: line.partition("\t")[0]):
        rows = [line.rstrip("\n").split("\t") for line in lines]
        slots = tuple(
            (row[3], row[key]) for row in rows if row[3] not in ("loop", "SP", "stalk")
        )
        k = sum(slot == "LRRv" for slot, _ in slots)
        if k >= 3:
            yield rid, rows[0][1], slots, k - 2


def score(root, fold, test, train, ref):
    # Within each layout the saved test rows follow corpus order.
    ordered = sorted(test, key=lambda seq: tuple(s for s, _ in seq))
    truth, shared, exact, pos = [], [], [], []
    for seq in ordered:
        labels = [int(token) for kind, token in seq if kind == "LRRv"]
        truth.extend(labels)
        shared.extend([seq in train] * len(labels))
        exact.extend([test[seq][0] in train.get(seq, ())] * len(labels))
        pos.extend(range(1, len(labels) + 1))
    kept = np.array(shared) & (np.array(pos) >= 3) & ~np.array(exact)
    gains = []
    for seed in range(3):
        d = root / f"study-{fold}-{seed}"
        info = json.loads((d / "complete.json").read_text())
        assert digest(d / "targets.npz") == info["targets_sha256"]
        with np.load(d / "targets.npz") as keys:
            valid = keys["k"] >= 3
            for key, values in [("truth", truth), ("j", pos), ("public", shared)]:
                np.testing.assert_array_equal(keys[key][valid], values)
        for m in ("T1", "Tfull"):
            assert digest(d / (m + ".npy")) == info["arms"][m]["scores_sha256"]
        delta = (np.load(d / "T1.npy") - np.load(d / "Tfull.npy"))[valid]
        base = delta[np.array(shared) & (np.array(pos) >= 3)].mean()
        np.testing.assert_allclose(
            base,
            ref["shared"]["gain"]["T1-Tfull"]["paired_seeds"][fold][seed],
            atol=1e-10,
            rtol=0,
        )
        gains.append(float(delta[kept].mean()))
    return gains


def compare(root):
    ref = json.loads((HERE / "local/prefix.json").read_text())["groups"]
    # Intern amino acid strings to avoid retaining a full copy of every repeat.
    numbers = {}
    retained = {}
    with gzip.open(MODULES, "rt") as stream:
        for rid, animal, seq, _ in records(stream):
            code = tuple(numbers.setdefault(module, len(numbers)) for module in seq)
            assert rid not in retained
            retained[rid] = (animal, code, tuple(s for s, _ in seq))
    result = {}
    for fold in FOLDS:
        path = Path(f"work/vocab6/corpus.{fold}.tsv")
        train, test = {}, {}
        with path.open() as stream:
            for rid, animal, seq, n in records(stream):
                bc, code, layout = retained[rid]
                assert animal == bc and tuple(s for s, _ in seq) == layout
                if animal == fold:
                    assert seq not in test
                    test[seq] = code, n
                else:
                    train.setdefault(seq, set()).add(code)
        counts = Counter()
        for seq, (code, n) in test.items():
            label = "shared" if seq in train else "private"
            counts[label + "_rows"] += 1
            counts[label + "_targets"] += n
            if label == "shared" and code in train[seq]:
                counts["exact_rows"] += 1
                counts["exact_targets"] += n
        for label in ("shared", "private"):
            assert counts[label + "_targets"] == ref[label]["n"][fold]
        gains = score(root, fold, test, train, ref)
        result[fold] = {
            "source": digest(path),
            "counts": dict(counts),
            "shared_excluding_exact": gains,
        }
        print(fold, dict(counts), flush=True)
    total = sum((Counter(row["counts"]) for row in result.values()), Counter())
    assert total["private_rows"] == 58150 and total["shared_rows"] == 14516
    print(total)
    matrix = np.array([row["shared_excluding_exact"] for row in result.values()])
    print(matrix.mean(), matrix.mean(axis=1))
    return {
        "modules": digest(MODULES),
        "folds": result,
        "total": dict(total),
        "mean": float(matrix.mean()),
        "seed_sd": float(matrix.mean(axis=0).std(ddof=1)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    save_json(HERE / "local/label_overlap.json", compare(parser.parse_args().root))
