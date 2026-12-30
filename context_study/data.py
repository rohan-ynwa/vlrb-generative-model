"""Lossless row membership for splits, aligned prefixes for LRRv prediction."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vlrtools.corpus import load_corpus

FOLDS = ("ATAAAT", "ATACAT", "ATAGAT", "ATATAT", "ATTAAT", "ATTTAT")
MAX_K = 10
DATA = Path("work/vocab6")


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for buf in iter(lambda: f.read(1048576), b""):
            h.update(buf)
    return h.hexdigest()


@dataclass
class Rows:
    # nt (or -1), LRR1, up to MAX_K variable labels. CP/CT affect identity only.
    x: np.ndarray
    k: np.ndarray
    animal: np.ndarray
    owners: np.ndarray

    def public(self, training):
        bits = sum(1 << int(a) for a in np.unique(self.animal[training]))
        return (self.owners & bits) != 0

    def targets(self, selected):
        row, j = np.nonzero(selected[:, None] & (np.arange(MAX_K) < self.k[:, None]))
        return np.stack((row, j + 1), axis=1)

    def keys(self, selected, training):
        row, j = self.targets(selected).T
        return {
            "row": row,
            "j": j,
            "k": self.k[row],
            "nt": self.x[row, 0] >= 0,
            "terminal": j == self.k[row],
            "public": self.public(training)[row],
            "truth": self.x[row, j + 1],
        }


def unpack(c):
    if tuple(c.animals_of) != FOLDS:
        raise ValueError("Unexpected animal set or ordering")
    parts = []
    for layout, g in sorted(c.groups.items()):
        names = [c.slot_types[i] for i in layout]
        k = names.count("LRRv")
        nt = int(names[0] == "LRR-NT")
        if not 1 <= k <= MAX_K or names != ["LRR-NT"] * nt + ["LRR1"] + ["LRRv"] * k + [
            "CP",
            "LRR-CT",
        ]:
            raise ValueError(f"Unrecognized layout {names}")
        t = np.ascontiguousarray(g["tokens"])
        a = g["animal"]
        x = np.full((len(t), MAX_K + 2), -1, dtype=np.int32)
        x[:, 1 - nt : 2 + k] = t[:, :-2]
        keys = t.view(np.dtype((np.void, t.itemsize * t.shape[1]))).ravel()
        _, idx = np.unique(keys, return_inverse=True)
        idx = idx.ravel()
        bit = np.left_shift(1, a)
        owners = np.zeros(idx.max() + 1, dtype=np.int16)
        np.bitwise_or.at(owners, idx, bit)
        if np.unique(idx * len(FOLDS) + a).size != len(t):
            raise ValueError("Expected unique within-animal rows")
        parts.append((x, np.full(len(t), k, dtype=np.int64), a, owners[idx]))
    return Rows(*(np.concatenate(z) for z in zip(*parts)))


def load(fold, root=DATA):
    source = root / f"corpus.{fold}.tsv"
    vocab = root / f"voc.{fold}.tsv"
    data = unpack(load_corpus(str(source)))
    train = data.animal != FOLDS.index(fold)
    info = {
        "fold": fold,
        "corpus_sha256": digest(source),
        "vocabulary_sha256": digest(vocab),
        "train_rows": int(train.sum()),
        "test_rows": int((~train).sum()),
    }
    return data, train, info


def support(data, train):
    classes = np.unique(data.x[train, 2:])
    return classes[classes >= 0]


def save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
