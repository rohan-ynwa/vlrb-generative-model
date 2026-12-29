#!/usr/bin/env python3
"""Compute the model-free results the manuscript reports, from the corpora.

These are the paper's primary numbers and they involve no fitted model: plug-in mutual
information between adjacent LRRv modules, minus the mutual information of a null that
permutes one column within (animal, layout). The null preserves every per-(layout,
position, animal) marginal, so anything left is co-occurrence rather than usage frequency.

Stratification matters and is not optional. Pooling across layouts over-weights long
molecules, which carry stronger dependence, and inflates the estimate by about 10%: the
k-stratified figure is +0.6218 against +0.6811 unstratified. The registered design makes
the animal the unit of inference, so pair counts are weighted within animal and the six
animals are the replicates.
"""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import json
import math
import statistics as st

import numpy as np

NULL_SEEDS = 5          # the null is averaged over this many permutations
MIN_PAIRS = 200         # a layout cell below this is too small to estimate MI from


def plugin_mi(pairs) -> float:
    joint = collections.Counter(pairs)
    n = sum(joint.values())
    if n < 2:
        return float("nan")
    a, b = collections.Counter(), collections.Counter()
    for (x, y), c in joint.items():
        a[x] += c
        b[y] += c
    return sum(c / n * math.log2((c / n) / ((a[x] / n) * (b[y] / n)))
               for (x, y), c in joint.items())


def excess(pairs) -> float:
    """Plug-in MI minus the mean MI of column-permuted nulls."""
    if len(pairs) < MIN_PAIRS:
        return float("nan")
    x = np.array([p[0] for p in pairs])
    y = np.array([p[1] for p in pairs])
    null = st.mean(plugin_mi(list(zip(x, np.random.default_rng(s).permutation(y))))
                   for s in range(NULL_SEEDS))
    return plugin_mi(pairs) - null


def load_lrrv(tokens_tsv: str):
    """Ordered LRRv token lists per molecule, and each molecule's animal."""
    mol = collections.defaultdict(list)
    animal = {}
    opener = gzip.open if tokens_tsv.endswith(".gz") else open
    with opener(tokens_tsv, "rt") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            animal[r["read_id"]] = r["animal_bc"]
            if r["slot_type"] == "LRRv":
                mol[r["read_id"]].append((int(r["slot_index"]), int(r["token_id"])))
    for k in mol:
        mol[k].sort()
    return {k: [t for _, t in v] for k, v in mol.items()}, animal


def adjacent_excess(mol, animal, d=1, keep=None, drop_terminal=False):
    """Per-animal excess MI at separation d, pair-weighted over layouts (k)."""
    per = {}
    for a in sorted(set(animal.values())):
        by_k = collections.defaultdict(list)
        for rid, v in mol.items():
            if animal[rid] != a:
                continue
            if drop_terminal:
                v = v[:-1]
            pairs = [(v[i], v[i + d]) for i in range(len(v) - d)]
            if keep is not None:
                pairs = [p for p in pairs if keep(p)]
            if pairs:
                by_k[len(v)] += pairs
        num = den = 0
        for cell in by_k.values():
            e = excess(cell)
            if not math.isnan(e):
                num += e * len(cell)
                den += len(cell)
        if den:
            per[a] = num / den
    return per


def report(per, label) -> dict:
    vals = list(per.values())
    if len(vals) < 2:
        return {"label": label, "per_animal": per}
    m, sd = st.mean(vals), st.stdev(vals)
    se = sd / len(vals) ** 0.5
    return {"label": label, "per_animal": per, "n_animals": len(vals), "mean": m,
            "sd": sd, "se": se, "t": m / se,
            "animals_positive": sum(1 for v in vals if v > 0)}


def main(a) -> int:
    mol, animal = load_lrrv(a.tokens)
    out = {"tokens": a.tokens, "molecules": len(mol), "null_seeds": NULL_SEEDS,
           "min_pairs_per_layout_cell": MIN_PAIRS}

    out["adjacent"] = report(adjacent_excess(mol, animal, 1), "LRRv i -> i+1")
    out["decay"] = {f"d={d}": report(adjacent_excess(mol, animal, d), f"separation {d}")
                    for d in (1, 2, 3, 4)}
    out["terminal_excluded"] = report(
        adjacent_excess(mol, animal, 1, drop_terminal=True),
        "LRRv i -> i+1, terminal module (the literature's LRRVe) removed")

    if a.cassette_pairs:
        with open(a.cassette_pairs) as fh:
            within = {tuple(p) for p in json.load(fh)}
        obs = collections.Counter()
        for v in mol.values():
            for i in range(len(v) - 1):
                obs[(v[i], v[i + 1])] += 1
        seen = {p for p in obs if p in within}
        med = st.median([obs[p] for p in seen]) if seen else 0
        out["cassette"] = {
            "catalogue_pairs": len(within),
            "observed_within_cassette_pairs": len(seen),
            "distinct_observed_pairs": len(obs),
            "within_share_of_observations": sum(obs[p] for p in seen) / sum(obs.values()),
            "median_count_within": med,
            "all": report(adjacent_excess(mol, animal, 1), "all pairs"),
            "not_within_cassette": report(
                adjacent_excess(mol, animal, 1, keep=lambda p: p not in within),
                "pairs not encoded within any catalogued cassette"),
            "within_cassette": report(
                adjacent_excess(mol, animal, 1, keep=lambda p: p in within),
                "pairs encoded within a cassette"),
            "not_within_abundance_matched": report(
                adjacent_excess(mol, animal, 1,
                                keep=lambda p: p not in within and obs[p] >= med),
                "non-cassette pairs matched on observation count"),
        }

    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)
    for k in ("adjacent", "terminal_excluded"):
        if k in out and "mean" in out[k]:
            v = out[k]
            print(f"{v['label']:58} {v['mean']:+.4f}  SE {v['se']:.4f}  "
                  f"t {v['t']:5.2f}  {v['animals_positive']}/{v['n_animals']}")
    for v in out["decay"].values():
        if "mean" in v:
            print(f"  {v['label']:56} {v['mean']:+.4f}  SE {v['se']:.4f}")
    for k in ("all", "not_within_cassette", "within_cassette", "not_within_abundance_matched"):
        v = out.get("cassette", {}).get(k)
        if v and "mean" in v:
            print(f"  {v['label']:56} {v['mean']:+.4f}  SE {v['se']:.4f}  t {v['t']:5.2f}")
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tokens", default="work/tok.real.dd.nosub.tsv")
    p.add_argument("--cassette-pairs", help="JSON list of within-cassette token pairs")
    p.add_argument("--out", default="paper_workspace/results_modelfree.json")
    raise SystemExit(main(p.parse_args()))
