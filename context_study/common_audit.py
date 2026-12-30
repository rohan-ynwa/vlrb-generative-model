"""Verify the variable labels in every common-threshold corpus without the k-mer filter."""

import csv
import gzip
import json
from collections import defaultdict

import numpy as np

from .common_vocab import DATA, HERE, MODULES, PLAN, SLOT, SOURCE
from .data import FOLDS, digest, save_json


def direct_map(sequences, train, vocab, threshold):
    representatives = {
        entry["representative_aa"]: int(entry["token_id"])
        for entry in vocab
        if entry["slot_type"] == SLOT
    }
    assert set(representatives) <= train
    unknown = next(int(x["token_id"]) for x in vocab if x["slot_type"] == "OOV")
    out = {}
    for size in sorted({len(x) for x in sequences}):
        strings = sorted(s for s in sequences if len(s) == size)
        refs = sorted(s for s in representatives if len(s) == size)
        if not refs:
            assert not train.intersection(strings)
            out.update({s: unknown for s in strings})
            continue

        # Representatives of one length are created in lexical order. Every
        # clustering string must hit its first eligible representative, which
        # cannot follow that string. New strings take the closest match.
        def array(words, width=size):
            return np.frombuffer("".join(words).encode(), dtype=np.uint8).reshape(
                -1, width
            )

        matrix = array(refs)
        for start in range(0, len(strings), 256):
            block = strings[start : start + 256]
            matches = (array(block)[:, None, :] == matrix[None, :, :]).sum(axis=2)
            eligible = matches >= size * threshold
            first = eligible.argmax(axis=1)
            best = matches.argmax(axis=1)
            for i, s in enumerate(block):
                index = first[i] if s in train else best[i]
                if s in train:
                    assert eligible[i, index] and refs[index] <= s
                    if s in representatives:
                        assert refs[index] == s
                out[s] = representatives[refs[index]] if eligible[i, index] else unknown
    return out


def audit():
    by_animal = defaultdict(set)
    reads = defaultdict(list)
    with gzip.open(MODULES, "rt") as f:
        next(f)
        for line in f:
            fields = line.split("\t")
            if fields[3] == SLOT:
                seq = fields[6]
                by_animal[fields[1]].add(seq)
                reads[fields[0]].append(seq)
    strings = set.union(*by_animal.values())
    results = {}
    for fold in FOLDS:
        stats = json.loads((SOURCE / f"stats.{fold}.json").read_text())
        excluded = set(stats["validation_animal"]) | {fold}
        assert len(excluded) == 2 and excluded <= set(FOLDS)
        train = set.union(
            *(by_animal[animal] for animal in FOLDS if animal not in excluded)
        )
        with (DATA / f"voc.{fold}.tsv").open() as f:
            vocab = list(csv.DictReader(f, delimiter="\t"))
        labels = direct_map(strings, train, vocab, PLAN["threshold"])
        indices = defaultdict(int)
        path = DATA / f"corpus.{fold}.tsv"
        with path.open() as f:
            next(f)
            for line in f:
                rid, _, _, slot, token = line.rstrip().split("\t")
                if slot == SLOT:
                    assert labels[reads[rid][indices[rid]]] == int(token)
                    indices[rid] += 1
        assert all(len(reads[rid]) == n for rid, n in indices.items())
        results[fold] = {
            "corpus": digest(path),
            "checked_variable_tokens": sum(indices.values()),
            "rows": len(indices),
            "clustering_animals": sorted(set(FOLDS) - excluded),
        }
        print(fold, results[fold]["checked_variable_tokens"], flush=True)
    return {
        "threshold": PLAN["threshold"],
        "module_table": digest(MODULES),
        "folds": results,
    }


if __name__ == "__main__":
    save_json(HERE / "local/common75_audit.json", audit())
