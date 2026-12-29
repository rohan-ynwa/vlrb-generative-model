#!/usr/bin/env python3
"""Loading molecules, and the shuffled corpus that calibrates the null.

The primary endpoint compares the model against itself refitted on a corpus in which
module co-occurrence has been destroyed and nothing else has. The shuffle permutes each
slot column independently WITHIN one animal, so every column keeps exactly the same
multiset of tokens: all slot marginals, every molecule length and the vocabulary are
unchanged, and the only thing destroyed is which modules travel together.

Shuffling within an animal leaves that animal's inherited cassettes intact and removes
only assembly co-occurrence. Shuffling across animals removes both, and the difference
between the two is the inherited component. Both are provided here.

A column is one (animal, slot type, slot index) group. Permuting by slot type alone
would let a token move between the first and second variable slot, which changes the
arrangement as well as the pairing; permuting per index keeps arrangement fixed.
"""
from __future__ import annotations

import collections

import numpy as np


class Corpus:
    """Molecules grouped by length, each group a dense (n, M) int32 token array.

    Grouped by slot LAYOUT, so every molecule in a group shares its slot types and the
    order average can run one permutation group per batch. Length is not enough: a
    molecule whose N-terminus was occluded by the forward primer carries no LRR-NT, so
    the same length holds two different layouts.

    Backed by numpy rather than per-molecule dicts. The full library is 5.98M tokens
    over 825k molecules; as Python objects that is gigabytes and sends the machine into
    swap, where it makes no progress at all. As int32 arrays it is about 25MB.
    """

    def __init__(self, groups, slot_types, n_tokens, animals_of):
        self.groups = groups            # length -> {"tokens": (n,M) int32, "slots": (M,) int8, "animal": (n,) int16}
        self.slot_types = list(slot_types)
        self.slot_index = {s: i for i, s in enumerate(self.slot_types)}
        self.n_tokens = int(n_tokens)
        self.animals_of = list(animals_of)   # int16 code -> barcode

    def __len__(self):
        return int(sum(g["tokens"].shape[0] for g in self.groups.values()))

    def length_counts(self):
        out = collections.Counter()
        for layout, g in self.groups.items():
            out[len(layout)] += int(g["tokens"].shape[0])
        return dict(out)

    def animals(self):
        return sorted(self.animals_of)

    def public_mask(self):
        """Per molecule: is its exact token sequence present in more than one animal?

        proposal.tex fixes the rule before any training: "A sequence observed in more
        than one animal is removed from all evaluation folds and retained in training
        only." Without it, roughly three quarters of every held-out set has a literal
        copy in the training animals, the real arm can memorise them and the shuffled
        arm cannot, and the endpoint inflates for a reason that has nothing to do with
        assembly.

        Identity is taken at the TOKEN level rather than the amino-acid level, because
        tokens are what the model sees. The source paper counts 1.71% of sequences as
        shared at 100% amino-acid identity; after the vocabulary is coarsened to the
        frozen thresholds that becomes 74.4% of molecules. The coarsening is what
        creates the exposure, so the control has to be applied where the exposure is.
        """
        owners = collections.defaultdict(set)
        for layout, g in self.groups.items():
            toks = g["tokens"]
            for row in range(toks.shape[0]):
                owners[(layout, toks[row].tobytes())].add(int(g["animal"][row]))
        out = {}
        for layout, g in self.groups.items():
            toks = g["tokens"]
            out[layout] = np.array(
                [len(owners[(layout, toks[row].tobytes())]) > 1
                 for row in range(toks.shape[0])], dtype=bool)
        return out

    def drop_public(self, public=None):
        """Return a corpus with molecules seen in more than one animal removed."""
        public = self.public_mask() if public is None else public
        out = {}
        for layout, g in self.groups.items():
            keep = ~public[layout]
            if keep.any():
                out[layout] = {"tokens": g["tokens"][keep], "slots": g["slots"],
                               "animal": g["animal"][keep]}
        return Corpus(out, self.slot_types, self.n_tokens, self.animals_of)

    def subset(self, animals, exclude=False):
        keep = {self.animals_of.index(a) for a in animals}
        out = {}
        for layout, g in self.groups.items():
            sel = np.isin(g["animal"], list(keep))
            if exclude:
                sel = ~sel
            if sel.any():
                out[layout] = {"tokens": g["tokens"][sel], "slots": g["slots"],
                               "animal": g["animal"][sel]}
        return Corpus(out, self.slot_types, self.n_tokens, self.animals_of)

    def batches(self, batch_size, rng=None):
        keys = list(self.groups)
        if rng is not None:
            rng.shuffle(keys)
        for layout in keys:
            g = self.groups[layout]
            n = g["tokens"].shape[0]
            order = rng.permutation(n) if rng is not None else np.arange(n)
            for start in range(0, n, batch_size):
                idx = order[start:start + batch_size]
                toks = g["tokens"][idx]
                yield toks, np.broadcast_to(g["slots"], toks.shape)


def shuffle_corpus(corpus, rng, within_animal=True, only=None, strata=None):
    """Permute each slot column independently, preserving every marginal.

    A column is one (length group, slot position, animal) when within_animal, or
    (length group, slot position) across animals. Permuting within a column keeps that
    column's multiset of tokens exactly as it was, so all slot marginals, every molecule
    length and the vocabulary are unchanged, and the only thing destroyed is which
    modules travel together.

    With `only` set to a collection of slot type names, every other column is left
    untouched. Shuffling one slot at a time attributes the endpoint to a slot, which
    shuffling all of them cannot: a per-slot decomposition of the all-shuffled run
    reports where the bits are counted, not which column they came from.

    With `strata` set to a {token_id: stratum} map, permutation is confined within a
    stratum, so the endpoint measures identity BEYOND whatever the stratum encodes.
    """
    out = {}
    for layout, g in corpus.groups.items():
        toks = g["tokens"].copy()
        for j in range(len(layout)):
            if only is not None and corpus.slot_types[layout[j]] not in only:
                continue
            if strata is not None:
                # Permute only WITHIN a stratum, so whatever the stratum encodes survives
                # the shuffle and only identity beyond it is destroyed. A token's cluster
                # id determines its own amino-acid length, because cluster() indexes
                # candidates by length, so an unstratified shuffle also destroys the
                # length and the endpoint picks that up as dependence.
                col = toks[:, j]
                key = np.array([strata.get(int(t), -1) for t in col])
                for a in (np.unique(g["animal"]) if within_animal else [None]):
                    in_animal = np.ones(len(col), bool) if a is None else g["animal"] == a
                    for s in np.unique(key[in_animal]):
                        rows = np.flatnonzero(in_animal & (key == s))
                        if rows.size > 1:
                            toks[rows, j] = toks[rng.permutation(rows), j]
                continue
            if within_animal:
                for a in np.unique(g["animal"]):
                    rows = np.flatnonzero(g["animal"] == a)
                    toks[rows, j] = toks[rng.permutation(rows), j]
            else:
                toks[:, j] = toks[rng.permutation(toks.shape[0]), j]
        out[layout] = {"tokens": toks, "slots": g["slots"], "animal": g["animal"]}
    return Corpus(out, corpus.slot_types, corpus.n_tokens, corpus.animals_of)


def load_corpus(tokens_tsv):
    """Stream tokens.tsv into per-length arrays. Never materialises per-molecule objects."""
    rows_by_read = collections.defaultdict(list)
    slot_names, n_tokens = set(), 0
    with open(tokens_tsv) as fh:
        header = fh.readline().rstrip("\n").split("\t")
        ci = {c: i for i, c in enumerate(header)}
        for line in fh:
            f = line.rstrip("\n").split("\t")
            st = f[ci["slot_type"]]
            if st in ("SP", "stalk"):
                continue
            slot_names.add(st)
            tid = int(f[ci["token_id"]])
            n_tokens = max(n_tokens, tid + 1)
            rows_by_read[f[ci["read_id"]]].append(
                (int(f[ci["slot_index"]]), st, tid, f[ci["animal_bc"]]))

    slot_types = sorted(slot_names)
    sidx = {s: i for i, s in enumerate(slot_types)}
    animals_of = sorted({r[3] for rows in rows_by_read.values() for r in rows})
    acode = {a: i for i, a in enumerate(animals_of)}

    # Keyed by the LAYOUT, not by length. Length does not determine layout: a molecule
    # whose N-terminus the forward primer occluded has no LRR-NT, so at length 6 both
    # (LRR-NT, LRR1, LRRv, CP, LRR-CT, loop) and (LRR1, LRRv, LRRv, CP, LRR-CT, loop)
    # occur. Grouping by length and taking the layout from the first molecule staged
    # would relabel one of them as the other. There are 17 layouts in the full library.
    staged = collections.defaultdict(lambda: ([], []))
    for read_id, rows in rows_by_read.items():
        rows.sort(key=lambda r: r[0])
        layout = tuple(sidx[r[1]] for r in rows)
        toks, animals = staged[layout]
        toks.append([r[2] for r in rows])
        animals.append(acode[rows[0][3]])
    groups = {layout: {"tokens": np.asarray(t, dtype=np.int32),
                       "slots": np.asarray(layout, dtype=np.int64),
                       "animal": np.asarray(a, dtype=np.int16)}
              for layout, (t, a) in staged.items()}
    return Corpus(groups, slot_types, n_tokens, animals_of)


def slot_vocab_mask(corpus: Corpus) -> np.ndarray:
    """(n_slot_types, n_tokens) boolean: which tokens may fill which slot.

    Built from the corpus rather than from the vocabulary file so that a token never
    seen in a slot cannot be predicted there, which is what keeps each factor a
    distribution over the slot's own vocabulary.
    """
    mask = np.zeros((len(corpus.slot_types), corpus.n_tokens), dtype=bool)
    for g in corpus.groups.values():
        for j, sl in enumerate(g["slots"]):
            mask[sl, np.unique(g["tokens"][:, j])] = True
    return mask
