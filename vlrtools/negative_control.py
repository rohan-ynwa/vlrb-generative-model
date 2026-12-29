#!/usr/bin/env python3
"""Generate a corpus that is independent BY CONSTRUCTION, matched to the real one.

The pipeline has produced five measurement artefacts, found one at a time by five
different ad hoc probes, in no order of size. That search has no ordering principle, so
there is no reason to think it is near exhaustive. This replaces it with something
mechanical: push data that contains no dependence at all through every downstream step
and see what Delta the pipeline reports. That number is the artefact floor.

If the floor is above the pre-specified margin, the pipeline cannot resolve the effect
the study was registered to detect, and no individual fix matters until the floor comes
down. Any step that manufactures bits shows up here without anyone having to guess which
step it was, which is the point.

WHAT IS MATCHED to the real corpus, per animal:
  - the layout distribution, so molecule lengths and slot sequences are identical
  - the per (animal, layout, slot) token marginals
  - the clone-size distribution, so clonal structure is reproduced rather than erased

WHAT IS DESTROYED: any dependence between slots. Each slot of each clone founder is
drawn independently from its own marginal, so the true Delta for this corpus is exactly
zero. Anything the pipeline reports above zero is manufactured by the pipeline.

WHAT THIS DOES NOT COVER: generation is at the token level, so artefacts introduced by
the clustering that builds tokens from raw strings are not exercised. A full control
would generate raw sequences and cluster them. Stated rather than implied; the clustering
step needs its own control.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import sys

import numpy as np


def summarise(path: str):
    """Per (animal, layout, slot) marginals and per-animal clone-size distribution."""
    per = collections.defaultdict(list)
    with open(path) as fh:
        header = fh.readline().rstrip("\n").split("\t")
        ci = {c: i for i, c in enumerate(header)}
        for line in fh:
            f = line.rstrip("\n").split("\t")
            per[f[ci["read_id"]]].append((int(f[ci["slot_index"]]), f[ci["slot_type"]],
                                          int(f[ci["token_id"]]), f[ci["animal_bc"]]))
    marg = collections.defaultdict(collections.Counter)   # (animal, layout, j) -> Counter
    clones = collections.defaultdict(collections.Counter)  # animal -> Counter of molecule
    layouts = collections.defaultdict(collections.Counter)  # animal -> Counter of layout
    for rid, rows in per.items():
        rows.sort()
        layout = tuple(t for _, t, _, _ in rows)
        animal = rows[0][3]
        key = tuple(t for _, _, t, _ in rows)
        layouts[animal][layout] += 1
        clones[animal][(layout, key)] += 1
        for j, (_, _, tok, _) in enumerate(rows):
            marg[(animal, layout, j)][tok] += 1
    return marg, clones, layouts


def inject(out, slot_a: str, slot_b: str, p_copy: float, rng):
    """Make slot_b a deterministic function of slot_a with probability p_copy.

    This converts the negative control into a POSITIVE control with analytically known
    dependence. A floor alone cannot distinguish "the pipeline adds no artefact" from
    "the estimator sees nothing at all, including real signal", so the floor is only
    interpretable alongside a recovery curve.

    The map g is a fixed permutation-style assignment from slot_a's symbols onto
    slot_b's, so I(a;b) = p_copy * H(b) under the construction when the marginals are
    matched. The realised MI is measured from the emitted corpus rather than assumed.
    """
    # g maps slot_a's symbols ONTO slot_b's symbols. Building it from slot_b onto itself
    # gives a near-identity map and injects almost nothing, which is what a first version
    # of this function did; the recovery curve was flat and that is how it was caught.
    src = collections.defaultdict(set)
    dst = collections.defaultdict(set)
    for animal, layout, toks in out:
        if slot_a in layout and slot_b in layout:
            src[layout].add(toks[layout.index(slot_a)])
            dst[layout].add(toks[layout.index(slot_b)])
    gmap = {}
    for layout in src:
        a_syms, b_syms = sorted(src[layout]), sorted(dst[layout])
        if not b_syms:
            continue
        gmap[layout] = {v: b_syms[i % len(b_syms)] for i, v in enumerate(a_syms)}
    res = []
    for animal, layout, toks in out:
        if slot_a in layout and slot_b in layout and rng.random() < p_copy:
            ja, jb = layout.index(slot_a), layout.index(slot_b)
            t = list(toks)
            t[jb] = gmap[layout].get(toks[ja], t[jb])
            res.append((animal, layout, tuple(t)))
        else:
            res.append((animal, layout, toks))
    return res


def measure_pair_mi(out, slot_a: str, slot_b: str) -> float:
    """Plug-in MI between the two injected slots, so the target is measured not assumed."""
    joint = collections.Counter()
    for animal, layout, toks in out:
        if slot_a in layout and slot_b in layout:
            joint[(toks[layout.index(slot_a)], toks[layout.index(slot_b)])] += 1
    n = sum(joint.values())
    if not n:
        return 0.0
    pa, pb = collections.Counter(), collections.Counter()
    for (x, y), c in joint.items():
        pa[x] += c; pb[y] += c
    return sum(c / n * math.log2((c / n) / ((pa[x] / n) * (pb[y] / n)))
               for (x, y), c in joint.items())


def generate(marg, clones, layouts, rng: np.random.Generator):
    """Draw independent founders, then replicate them on the real clone-size profile."""
    out = []
    for animal in sorted(layouts):
        # the real clone sizes for this animal, as a multiset to be re-used
        sizes = sorted(clones[animal].values(), reverse=True)
        # which layout each synthetic clone takes, matched to the real layout mix
        lay_list = list(layouts[animal])
        lay_w = np.array([layouts[animal][l] for l in lay_list], dtype=float)
        lay_w /= lay_w.sum()
        for size in sizes:
            layout = lay_list[rng.choice(len(lay_list), p=lay_w)]
            founder = []
            for j in range(len(layout)):
                c = marg[(animal, layout, j)]
                toks = np.fromiter(c.keys(), dtype=np.int64)
                w = np.fromiter(c.values(), dtype=float)
                founder.append(int(toks[rng.choice(len(toks), p=w / w.sum())]))
            for _ in range(size):           # replicate the founder, as a clone does
                out.append((animal, layout, tuple(founder)))
    return out


def main(a) -> int:
    rng = np.random.default_rng(a.seed)
    marg, clones, layouts = summarise(a.tokens)
    synth = generate(marg, clones, layouts, rng)
    realised_mi = None
    if a.inject_p > 0:
        synth = inject(synth, a.inject_a, a.inject_b, a.inject_p, rng)
        realised_mi = measure_pair_mi(synth, a.inject_a, a.inject_b)
    with open(a.out, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["read_id", "animal_bc", "slot_index", "slot_type", "token_id"])
        for i, (animal, layout, toks) in enumerate(synth):
            for j, (st, tok) in enumerate(zip(layout, toks)):
                w.writerow([f"syn{i}", animal, j, st, tok])
    stats = {"synthetic_molecules": len(synth),
             "animals": sorted(layouts),
             "real_molecules": sum(sum(c.values()) for c in clones.values()),
             "real_distinct": sum(len(c) for c in clones.values()),
             "inject": {"slot_a": a.inject_a, "slot_b": a.inject_b, "p_copy": a.inject_p},
             "true_delta": 0.0 if a.inject_p == 0 else None,
             "measured_injected_pair_mi_bits": realised_mi,
             "note": ("slots drawn independently; any reported Delta is pipeline artefact"
                      if a.inject_p == 0 else
                      "dependence injected into one pair; recovered value should track "
                      "measured_injected_pair_mi_bits")}
    json.dump(stats, sys.stdout, indent=1)
    sys.stdout.write("\n")
    if a.stats:
        with open(a.stats, "w") as fh:
            json.dump(stats, fh, indent=1)
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tokens", required=True, help="real tokens.tsv to match")
    p.add_argument("--out", required=True)
    p.add_argument("--stats")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--inject-p", type=float, default=0.0,
                   help="probability that slot_b copies a deterministic function of "
                        "slot_a. 0 is the negative control; >0 makes it a positive one.")
    p.add_argument("--inject-a", default="LRR1")
    p.add_argument("--inject-b", default="CP")
    raise SystemExit(main(p.parse_args()))
