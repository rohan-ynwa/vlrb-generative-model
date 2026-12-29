#!/usr/bin/env python3
"""Sample a synthetic repertoire from a fitted model, for out-of-sample closure.

The two endpoints in this project live on different scales. The model-free estimator
reports excess mutual information between adjacent modules; the fitted estimator reports
a cross-entropy difference between two arms. Both are positive in all six animals, and
that is as far as either can take the other.

This closes the gap. Fit on five animals, sample a repertoire the size of the sixth, then
run the MODEL-FREE estimator on the generated molecules and compare to the value it
reports on the real held-out animal. If a model trained on five individuals reproduces,
out of sample, the dependence an independent estimator measures in the sixth, the two
instruments are measuring one thing.

It is not circular. The mutual information was never in the loss, which is per-position
cross-entropy, and the held-out animal was never in training. The shuffled arm is the
control: sampling from it should produce a repertoire whose excess MI is near zero, since
it was fit to a corpus with the co-occurrence destroyed.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import sys

import numpy as np
import torch

from vlrtools.corpus import load_corpus, slot_vocab_mask
from vlrtools.model import AssemblyModel, masked_log_probs


def layout_distribution(corpus):
    """Layouts and their frequencies, so generated molecules match the real length mix."""
    counts = collections.Counter()
    for layout, g in corpus.groups.items():
        counts[layout] += g["tokens"].shape[0]
    total = sum(counts.values())
    layouts = list(counts)
    return layouts, np.array([counts[l] / total for l in layouts])


def sample(model, layout, n, mask, device, temperature=1.0):
    """Autoregressively fill one layout, n molecules at a time.

    Position j is sampled from the model's distribution for that slot given tokens < j,
    restricted to the slot's own vocabulary by the same mask the likelihood uses, so a
    sampled molecule is always in the support the model was scored on.
    """
    M = len(layout)
    slots = torch.as_tensor(np.tile(layout, (n, 1)), dtype=torch.long, device=device)
    toks = torch.zeros((n, M), dtype=torch.long, device=device)
    with torch.no_grad():
        for j in range(M):
            logits = model(toks, slots)
            lp = masked_log_probs(logits[:, j] / temperature,
                                  slots[:, j], mask)
            toks[:, j] = torch.multinomial(lp.exp(), 1).squeeze(-1)
    return toks.cpu().numpy()


def main(a) -> int:
    device = torch.device(a.device if a.device != "auto"
                          else ("cuda" if torch.cuda.is_available() else "cpu"))
    ck = torch.load(a.checkpoint, map_location=device, weights_only=False)
    corpus = load_corpus(a.tokens)
    mask = torch.as_tensor(slot_vocab_mask(corpus), device=device)
    cfg = ck["config"]
    model = AssemblyModel(ck["n_tokens"], ck["n_slots"], width=cfg["width"],
                          layers=cfg["layers"], heads=cfg["heads"], dropout=0.0).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    layouts, weights = layout_distribution(corpus.subset([ck["fold"]]))
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    draw = rng.multinomial(a.n, weights)

    rows = 0
    with open(a.out, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["read_id", "animal_bc", "slot_index", "slot_type", "token_id"])
        for layout, k in zip(layouts, draw):
            if not k:
                continue
            for chunk in range(0, int(k), a.batch_size):
                n = min(a.batch_size, int(k) - chunk)
                toks = sample(model, list(layout), n, mask, device, a.temperature)
                for r in range(n):
                    for j, slot in enumerate(layout):
                        w.writerow([f"gen{rows}", ck["fold"], j,
                                    corpus.slot_types[slot], int(toks[r, j])])
                    rows += 1

    out = {"checkpoint": a.checkpoint, "fold": ck["fold"], "arm": ck["arm"],
           "seed_of_fit": ck["seed"], "sampling_seed": a.seed,
           "molecules_generated": rows, "temperature": a.temperature,
           "layouts_used": len(layouts)}
    json.dump(out, sys.stdout, indent=1)
    sys.stdout.write("\n")
    if a.stats:
        with open(a.stats, "w") as fh:
            json.dump(out, fh, indent=1)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="a .pt written by run_matrix --save-models")
    p.add_argument("--tokens", required=True, help="the corpus the model was fitted on")
    p.add_argument("--out", required=True)
    p.add_argument("--stats")
    p.add_argument("--n", type=int, required=True, help="molecules to generate")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--device", default="auto")
    return p


if __name__ == "__main__":
    raise SystemExit(main(build_parser().parse_args()))
