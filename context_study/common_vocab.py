"""Change only the LRRv threshold, before collapsing any label sequences."""

import csv
import gzip
import json
from collections import Counter
from itertools import groupby
from pathlib import Path

import numpy as np

from vlrtools.build_vocab import EXCLUDED, cluster, match_cluster, representatives

from .counts import compare
from .data import FOLDS, digest, load, save_json, support

HERE = Path(__file__).parent
PLAN = json.loads((HERE / "common_plan.json").read_text())
FOLD = PLAN["fold_changed"]
SLOT = PLAN["slot"]
SOURCE = Path("work/vocab6")
MODULES = Path("work/mod_full.tsv.gz")
WORK = Path("work/common75")
DATA = WORK / "vocab6"
COUNTS = WORK / "counts"
ORIGINAL = Path("work/context_v1/counts")


def variable_train():
    excluded = {FOLD, PLAN["validation"]}
    with gzip.open(MODULES, "rt") as fh:
        next(fh)
        for line in fh:
            x = line.split("\t")
            if x[3] == SLOT and x[1] not in excluded:
                yield x[6]


def make_vocab(train, tau, old):
    assign = cluster(train, tau)
    reps = representatives(assign)
    counts = Counter(assign.values())
    ids = {}
    vocab = []
    remap = {}
    for tid, slot, aa, n in old:
        if slot == SLOT:
            if not ids:
                for s in sorted(assign, key=lambda x: (-counts[assign[x]], x)):
                    c = assign[s]
                    if c not in ids:
                        ids[c] = len(vocab)
                        vocab.append([str(len(vocab)), SLOT, s, str(counts[c])])
        else:
            remap[tid] = len(vocab)
            vocab.append([str(len(vocab)), slot, aa, n])
    assert vocab[-1][1] == "OOV"
    labels = {s: ids[c] for s, c in assign.items()}

    def label(s):
        if s not in labels:
            c = match_cluster(reps, s, tau)
            labels[s] = ids[c] if c is not None else len(vocab) - 1
        return labels[s]

    return vocab, remap, label


def write_vocab(path, header, rows):
    with path.open("w") as f:
        csv.writer(f, delimiter="\t", lineterminator="\n").writerows([header] + rows)


def paired_rows(old, new):
    with gzip.open(MODULES, "rt") as aa, (SOURCE / f"tok.{FOLD}.tsv").open() as tok:
        next(aa)
        next(tok)
        for line in aa:
            x = line.rstrip("\n").split("\t")
            if x[3] in EXCLUDED:
                continue
            y = next(tok).rstrip("\n").split("\t")
            assert x[:4] == y[:4]
            if x[3] == "loop":
                continue
            if x[3] == SLOT:
                assert old[2](x[6]) == int(y[4])
                value = new[2](x[6])
            else:
                value = new[1][y[4]]
            yield x[0], x[1], int(x[2]), x[3], int(y[4]), value
        assert tok.readline() == ""


def rebuild(old, new):
    base = WORK / "original.tsv"
    dest = DATA / f"corpus.{FOLD}.tsv"
    seen = [set(), set()]
    with base.open("w") as f, dest.open("w") as g:
        writers = [csv.writer(s, delimiter="\t", lineterminator="\n") for s in (f, g)]
        for w in writers:
            w.writerow(["read_id", "animal_bc", "slot_index", "slot_type", "token_id"])
        total = 0
        for rid, rows in groupby(paired_rows(old, new), key=lambda r: r[0]):
            seq = sorted(rows)
            total += 1
            bc = seq[0][1]
            for i, w in enumerate(writers):
                key = (bc, tuple((r[3], r[4 + i]) for r in seq))
                if key in seen[i]:
                    continue
                seen[i].add(key)
                w.writerows((rid, bc, j, s, t) for j, (s, t) in enumerate(key[1]))
    assert total == 974254
    assert digest(base) == digest(SOURCE / dest.name)
    print("Original corpus reproduced", total, [len(x) for x in seen], flush=True)


def build():
    DATA.mkdir(parents=True, exist_ok=True)
    original = json.loads((ORIGINAL / "manifest.json").read_text())
    tau = PLAN["threshold"]
    selection = {}
    for fold in FOLDS:
        stats = json.loads((SOURCE / f"stats.{fold}.json").read_text())
        assert (
            stats["holdout_animal"] == [fold]
            and stats["tokens_built_from"] == "argmax-median"
        )
        spec = stats["per_slot"][SLOT]
        selection[fold] = spec["selected"]["threshold"]
        assert (selection[fold] != tau) == (fold == FOLD)
        for stem, field in (("corpus", "corpus_sha256"), ("voc", "vocabulary_sha256")):
            p = SOURCE / f"{stem}.{fold}.tsv"
            assert digest(p) == original["folds"][fold][field]
            if fold != FOLD and not (DATA / p.name).exists():
                (DATA / p.name).symlink_to(p.resolve())
        if fold == FOLD:
            assert stats["validation_animal"] == [PLAN["validation"]]
            grid = {s["threshold"]: s for s in spec["sweep"]}
    name = f"voc.{FOLD}.tsv"
    with (SOURCE / name).open() as f:
        head, *rows = csv.reader(f, delimiter="\t")
    train = list(variable_train())
    assert len(train) == grid[tau]["train_tokens"]
    print("Training strings", len(train), len(set(train)), flush=True)
    old = make_vocab(train, selection[FOLD], rows)
    assert old[0] == rows
    new = make_vocab(train, tau, rows)
    assert sum(r[1] == SLOT for r in new[0]) == grid[tau]["n_types"]
    write_vocab(DATA / name, head, new[0])
    print("Verified original vocabulary, built new vocabulary", flush=True)
    rebuild(old, new)
    save_json(
        WORK / "inputs.json",
        {
            "original_thresholds": selection,
            "modules": digest(MODULES),
            "plan": digest(HERE / "common_plan.json"),
            "candidate": grid[tau],
            "old": grid[selection[FOLD]],
            "original_tokens": digest(SOURCE / f"tok.{FOLD}.tsv"),
            "original_corpus": digest(WORK / "original.tsv"),
        },
    )


def prepare():
    COUNTS.mkdir(exist_ok=True)
    manifest = json.loads((ORIGINAL / "manifest.json").read_text())
    for name, field in [
        ("protocol.json", "protocol"),
        ("data.py", "data_code"),
        ("counts.py", "counts_code"),
    ]:
        assert digest(HERE / name) == manifest[field]
    for fold in FOLDS:
        path = COUNTS / f"{fold}.npz"
        if fold != FOLD:
            if not path.exists():
                path.symlink_to((ORIGINAL / path.name).resolve())
            assert digest(path) == manifest["folds"][fold]["table_sha256"]
            continue
        data, train, info = load(fold, DATA)
        keys = data.keys(~train, train)
        assert np.isin(keys["truth"], support(data, train)).all()
        info.update(
            output_types=len(support(data, train)),
            targets=len(keys["row"]),
            private_rows=int(((~train) & ~data.public(train)).sum()),
        )
        arrays = keys.copy()
        for suffix in ("", "_all"):
            result = compare(data, train, keys, private=(suffix == ""))
            info["count" + suffix] = {
                name: stats for name, (_, stats) in result.items()
            }
            arrays.update({key + suffix: loss for key, (loss, _) in result.items()})
        np.savez_compressed(path, **arrays)
        info["table_sha256"] = digest(path)
        manifest["folds"][fold] = info
        print(info["count"]["prev2"]["all"], flush=True)
    manifest["sensitivity"] = digest(HERE / "common_plan.json")
    save_json(COUNTS / "manifest.json", manifest)


if __name__ == "__main__":
    build()
    prepare()
