#!/usr/bin/env python3
"""Held-out cross-entropy under two baselines the transformer has to beat.

The transformer has only ever been used as a measuring instrument for the dependence
endpoint. Nothing establishes it is a good model of anything, because the endpoint is a
difference between two fits and a difference cancels whatever both arms share, including
being bad. These are the two comparators that make its cross-entropy mean something:

  independent  P(token | slot type), the closed-form product model. This is H_0, the
               quantity REDESIGN.md specifies for the effect size, and no sequence model
               that loses to it has learned anything at all.

  markov       P(token | previous token, slot type pair), first order. This is the
               cheapest model that uses context, so it separates "context helps" from
               "a transformer helps". If the transformer does not beat it, the
               architecture is not earning its cost.

Both are fitted on the training animals and scored on the held-out animal, with additive
smoothing over the slot's own observed support so a held-out token that no training animal
carries takes finite probability rather than infinite surprise.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import sys

from vlrtools.corpus import load_corpus
from vlrtools.train import _public_of

LN2 = math.log(2.0)
# Interpolation strength for the second-order model: a context must be seen this many
# times before it carries half the weight against the first-order estimate.
TRI_PRIOR = 5.0


def fit(corpus, alpha: float):
    """Counts for both baselines, keyed by slot type and by adjacent slot-type pair."""
    uni = collections.defaultdict(collections.Counter)      # slot -> token counts
    bi = collections.defaultdict(collections.Counter)       # (slot_prev, tok_prev, slot) -> tokens
    tri = collections.defaultdict(collections.Counter)      # two tokens back
    for layout, g in corpus.groups.items():
        toks = g["tokens"]
        for row in range(toks.shape[0]):
            for j, slot in enumerate(layout):
                uni[slot][int(toks[row, j])] += 1
                if j:
                    key = (layout[j - 1], int(toks[row, j - 1]), slot)
                    bi[key][int(toks[row, j])] += 1
                if j > 1:
                    key2 = (int(toks[row, j - 2]), int(toks[row, j - 1]), slot)
                    tri[key2][int(toks[row, j])] += 1
    support = {slot: len(c) for slot, c in uni.items()}
    return {"uni": uni, "bi": bi, "tri": tri, "support": support, "alpha": alpha}


def score(model, corpus) -> dict:
    """Bits per molecule on the held-out corpus under each baseline."""
    uni, bi, support, alpha = model["uni"], model["bi"], model["support"], model["alpha"]
    tri = model["tri"]
    tot_ind = tot_mk = tot_mk2 = 0.0
    n = 0
    for layout, g in corpus.groups.items():
        toks = g["tokens"]
        for row in range(toks.shape[0]):
            for j, slot in enumerate(layout):
                t = int(toks[row, j])
                # support is the training support for this slot, widened by one for unseen
                v = support.get(slot, 0) + 1
                c = uni[slot]
                tot = sum(c.values())
                p_ind = (c.get(t, 0) + alpha) / (tot + alpha * v)
                tot_ind -= math.log(p_ind)
                if j:
                    key = (layout[j - 1], int(toks[row, j - 1]), slot)
                    cb = bi.get(key)
                    if cb:
                        tb = sum(cb.values())
                        p_mk = (cb.get(t, 0) + alpha) / (tb + alpha * v)
                    else:
                        p_mk = p_ind          # unseen context backs off to the marginal
                    tot_mk -= math.log(p_mk)
                else:
                    tot_mk -= math.log(p_ind)
                # Second order, INTERPOLATED with the first-order estimate by context
                # count. Backing off only when a context is wholly unseen makes the
                # second-order model worse than the first, because a context seen once
                # gives a confident wrong answer; that is a smoothing artefact and not a
                # statement about order, so it would be a strawman baseline.
                lower = p_mk if j else p_ind
                if j > 1:
                    ct = tri.get((int(toks[row, j - 2]), int(toks[row, j - 1]), slot))
                    if ct:
                        tt = sum(ct.values())
                        lam = tt / (tt + TRI_PRIOR)
                        p2 = lam * (ct.get(t, 0) / tt) + (1 - lam) * lower
                    else:
                        p2 = lower
                else:
                    p2 = lower
                tot_mk2 -= math.log(p2)
            n += 1
    return {"molecules": n,
            "independent_bits_per_molecule": tot_ind / n / LN2,
            "markov1_bits_per_molecule": tot_mk / n / LN2,
            "markov2_bits_per_molecule": tot_mk2 / n / LN2,
            "markov_gain_bits": (tot_ind - tot_mk) / n / LN2,
            "markov2_gain_over_markov1_bits": (tot_mk - tot_mk2) / n / LN2}


def tune_alpha(full, holdout, grid):
    """Choose alpha by leave-one-out over the training animals, never touching holdout.

    Counts do not depend on alpha, so each inner fit is scored across the whole grid
    rather than refitted per value. The inner split mirrors the outer one, public
    molecules included, so the selection criterion is the criterion being reported.
    """
    arms = ("markov1_bits_per_molecule", "independent_bits_per_molecule")
    train_animals = [x for x in full.animals() if x != holdout]
    totals = {arm: dict.fromkeys(grid, 0.0) for arm in arms}
    for val in train_animals:
        inner = fit(full.subset([holdout, val], exclude=True), grid[0])
        held = full.subset([val]).drop_public(_public_of(full, val))
        for alpha in grid:
            inner["alpha"] = alpha
            row = score(inner, held)
            for arm in arms:
                totals[arm][alpha] += row[arm]
    curves = {arm: {a: t / len(train_animals) for a, t in totals[arm].items()}
              for arm in arms}
    return {arm: min(curves[arm], key=curves[arm].get) for arm in arms}, curves


def main(a) -> int:
    full = load_corpus(a.tokens)
    test = full.subset([a.holdout_animal])
    train = full.subset([a.holdout_animal], exclude=True)
    before = len(test)
    if not a.keep_public:
        # the transformer is scored after this exclusion, so a comparable baseline must be
        test = test.drop_public(_public_of(full, a.holdout_animal))
    out = {"fold": a.holdout_animal,
           "eval_public_removed": before - len(test),
           "train_molecules": len(train), "test_molecules": len(test)}
    if a.tune_alpha:
        picked, curves = tune_alpha(full, a.holdout_animal, a.tune_alpha)
        counts = fit(train, a.tune_alpha[0])
        for arm, alpha in picked.items():
            counts["alpha"] = alpha
            out.update({k: v for k, v in score(counts, test).items() if k == arm})
        counts["alpha"] = picked["markov1_bits_per_molecule"]
        out["markov2_bits_per_molecule"] = score(counts, test)["markov2_bits_per_molecule"]
        out.update({"alpha_per_arm": picked, "validation_bits_by_alpha": curves,
                    "alpha_selected_on": "leave-one-out over the five training animals, "
                                         "each arm at its own argmin"})
    else:
        out.update({"alpha": a.alpha, "alpha_selected_on": "fixed, not fitted",
                    **score(fit(train, a.alpha), test)})
    json.dump(out, sys.stdout, indent=1)
    sys.stdout.write("\n")
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(out, fh, indent=1)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tokens", required=True)
    p.add_argument("--holdout-animal", required=True)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--tune-alpha", type=float, nargs="+", metavar="ALPHA",
                   help="choose alpha from this grid on a validation split of the "
                        "training animals; overrides --alpha")
    p.add_argument("--keep-public", action="store_true")
    p.add_argument("--out")
    return p


if __name__ == "__main__":
    raise SystemExit(main(build_parser().parse_args()))
