#!/usr/bin/env python3
"""Fit the assembly model on one fold, on the real corpus and on the shuffled corpus.

The primary endpoint is

    Delta_dep = H_shuf - H_real

where each H is the held-out cross-entropy in bits per molecule under the model fitted
to that corpus. Both sides are the same architecture at the same size with the same
tuning, the same vocabulary and the same length distribution, so capacity, smoothing and
length-conditioning cancel and the null sits at zero by construction. The question is
about lampreys, not about models: a model that may use context can always ignore it, so
"does context help" would be answered yes for capacity reasons alone.

Reported per fold:
  delta_dep_sym      the primary, on the order-averaged likelihood
  delta_dep_raw      the same on the unaveraged factorisation, descriptive only
  h_real, h_shuf     the two cross-entropies, in bits per molecule, conditional on M

The length term cancels in the difference and is omitted from both, which is why these
are conditional cross-entropies. Stated rather than implied.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import time
from typing import Dict

import numpy as np
import torch

from vlrtools.corpus import Corpus, load_corpus, shuffle_corpus, slot_vocab_mask
from vlrtools.model import (AssemblyModel, masked_log_probs, sequence_log_prob,
                            symmetrised_log_prob)

LN2 = math.log(2.0)


def device_for(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def evaluate(model: AssemblyModel, corpus: Corpus, mask: torch.Tensor,
             variable_slot: int, device: torch.device, batch_size: int) -> Dict[str, float]:
    """Held-out cross-entropy in bits per molecule, averaged and unaveraged."""
    model.eval()
    tot_sym = tot_raw = 0.0
    per_slot_tot = collections.defaultdict(float)
    n = 0
    with torch.no_grad():
        for toks, slots in corpus.batches(batch_size):
            t = torch.as_tensor(toks, dtype=torch.long, device=device)
            s = torch.as_tensor(slots, dtype=torch.long, device=device)
            tot_sym += -symmetrised_log_prob(model, t, s, mask, variable_slot).sum().item()
            tot_raw += -sequence_log_prob(model, t, s, mask).sum().item()
            lp = masked_log_probs(model(t, s), s, mask).gather(-1, t.unsqueeze(-1)).squeeze(-1)
            for j in range(s.shape[1]):
                per_slot_tot[int(s[0, j])] += -lp[:, j].sum().item()
            n += len(toks)
    per_slot = {corpus.slot_types[i]: v / n / LN2 for i, v in per_slot_tot.items()}
    return {"h_sym_bits": tot_sym / n / LN2, "h_raw_bits": tot_raw / n / LN2,
            "molecules": n, "per_slot_bits": per_slot}


def fit(corpus: Corpus, mask: torch.Tensor, variable_slot: int, args,
        device: torch.device, seed: int, log=print) -> AssemblyModel:
    torch.manual_seed(seed)
    model = AssemblyModel(corpus.n_tokens, len(corpus.slot_types),
                          width=args.width, layers=args.layers, heads=args.heads,
                          dropout=args.dropout, context=args.context).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    rng = np.random.default_rng(seed)
    steps_per_epoch = max(1, sum(1 for _ in corpus.batches(args.batch_size)))
    epochs = args.epochs
    if args.steps:
        epochs = max(1, round(args.steps / steps_per_epoch))
    step = 0
    history = []
    for epoch in range(epochs):
        model.train()
        running, batches = 0.0, 0
        for toks, slots in corpus.batches(args.batch_size, rng):
            t = torch.as_tensor(toks, dtype=torch.long, device=device)
            s = torch.as_tensor(slots, dtype=torch.long, device=device)
            loss = -sequence_log_prob(model, t, s, mask).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running += loss.item()
            batches += 1
            step += 1
        entry = {"epoch": epoch, "train_nats_per_molecule": running / batches,
                 "steps": step, "steps_per_epoch": steps_per_epoch}
        history.append(entry)
        log(json.dumps(entry))
    model.history = history
    return model


def _public_of(full, animal):
    """Public mask restricted to one animal's molecules, computed on the full corpus."""
    full_mask = full.public_mask()
    sub = full.subset([animal])
    out = {}
    for layout, g in sub.groups.items():
        owners = full_mask[layout]
        toks_full = full.groups[layout]["tokens"]
        idx = {toks_full[r].tobytes(): owners[r] for r in range(toks_full.shape[0])}
        out[layout] = np.array([idx[g["tokens"][r].tobytes()]
                                for r in range(g["tokens"].shape[0])], dtype=bool)
    return out


def main(args) -> int:
    device = device_for(args.device)
    full = load_corpus(args.tokens)
    mask = torch.as_tensor(slot_vocab_mask(full), device=device)
    variable_slot = full.slot_index[args.variable_slot]

    test = full.subset([args.holdout_animal])
    train = full.subset([args.holdout_animal], exclude=True)
    if not args.keep_public:
        before = len(test)
        test = test.drop_public(_public_of(full, args.holdout_animal))
        print(json.dumps({"public_removed_from_eval": before - len(test),
                          "eval_molecules": len(test)}), flush=True)
    print(json.dumps({"device": str(device), "slot_types": full.slot_types,
                      "n_tokens": full.n_tokens, "train_molecules": len(train),
                      "test_molecules": len(test), "holdout": args.holdout_animal}),
          flush=True)

    out = {"fold": args.holdout_animal, "seed": args.seed, "device": str(device),
           "config": {k: getattr(args, k) for k in
                      ("width", "layers", "heads", "dropout", "lr", "weight_decay",
                       "epochs", "batch_size")}}
    t0 = time.time()
    for arm in ("real", "shuffled"):
        corpus = train if arm == "real" else shuffle_corpus(
            train, np.random.default_rng(args.seed + 9000), within_animal=True)
        started = time.time()
        model = fit(corpus, mask, variable_slot, args, device, args.seed,
                    log=lambda m, a=arm: print(json.dumps({"arm": a, **json.loads(m)}), flush=True))
        out[arm] = evaluate(model, test, mask, variable_slot, device, args.batch_size)
        out[arm]["fit_seconds"] = time.time() - started
        # Kept in the result, not only in the log: a convergence check is worthless if a
        # pipe in the job script can delete the evidence, which is what happened on the
        # first full run.
        out[arm]["history"] = model.history
        print(json.dumps({"arm": arm, **out[arm]}), flush=True)

    out["delta_dep_sym"] = out["shuffled"]["h_sym_bits"] - out["real"]["h_sym_bits"]
    out["delta_dep_raw"] = out["shuffled"]["h_raw_bits"] - out["real"]["h_raw_bits"]
    out["total_seconds"] = time.time() - t0
    print(json.dumps({"delta_dep_sym": out["delta_dep_sym"],
                      "delta_dep_raw": out["delta_dep_raw"],
                      "total_seconds": out["total_seconds"]}), flush=True)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=1)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tokens", required=True)
    p.add_argument("--holdout-animal", required=True)
    p.add_argument("--variable-slot", default="LRRv")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out")
    p.add_argument("--device", default="auto")
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--context", type=int, default=0,
                   help="visible history in modules; 0 is unrestricted. Bands the causal "
                        "mask so only the previous N modules are seen.")
    p.add_argument("--steps", type=int, default=0,
                   help="target optimisation steps. Overrides --epochs. Corpora of "
                        "different size must be matched on steps, not epochs, or the "
                        "arm trained on less data is undertrained relative to the other.")
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--keep-public", action="store_true",
                   help="do NOT apply the registered exclusion of molecules seen in more "
                        "than one animal. Reproduces the contaminated baseline only.")
    return p


if __name__ == "__main__":
    raise SystemExit(main(build_parser().parse_args()))
