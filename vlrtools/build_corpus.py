#!/usr/bin/env python3
"""Build the scored corpus from a token table, reproducibly.

Every endpoint in this project is computed on tok.real.dd.nosub.tsv, and until now
nothing in the repository built it. It was produced by hand, so the primary corpus was
not reproducible from the code and a reader could not check what "dd" and "nosub" meant.
This is that step, written down.

Two transformations, both registered and both with their reason:

  nosub   Drop the `loop` slot. Its amino-acid string is a strict substring of LRR-CT's
          in 100% of molecules, because the annotator carves it out of LRR-CT by the same
          pass, so a model predicting loop conditioned on LRR-CT is reading its own input.
          Measured at 2.85 bits of the model-free bound before removal.

  dd      Deduplicate WITHIN animal, at the token level. The library is clonal: one
          sequence in ATAAAT carries 28,823 copies, 14.4% of that animal's molecules, and
          inverse-Simpson effective N over the whole library is 4,071 against 974,254
          observations. Clones are repeated observations of one assembly event, not
          independent draws. Deduplication is within animal, so a molecule shared BETWEEN
          animals survives here and is excluded later at scoring time by drop_public,
          which is a separate registered rule about a different thing.

The order matters and is not arbitrary: the sub-span slot is dropped FIRST, because two
molecules differing only in a `loop` token are the same molecule once that slot is gone,
and deduplicating before the drop would retain both.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import sys

SUBSPAN_SLOT = "loop"
HEADER = ["read_id", "animal_bc", "slot_index", "slot_type", "token_id"]


def load(path: str):
    """Token rows grouped into molecules, preserving slot order."""
    per = collections.defaultdict(list)
    animal = {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            per[r["read_id"]].append((int(r["slot_index"]), r["slot_type"], int(r["token_id"])))
            animal[r["read_id"]] = r["animal_bc"]
    for rid in per:
        per[rid].sort()
    return per, animal


def build(per, animal, drop_subspan: bool, dedup: bool):
    """Drop the sub-span slot, then keep one molecule per (animal, token tuple)."""
    kept, seen = [], set()
    n_subspan = n_dup = 0
    for rid, rows in per.items():
        if drop_subspan:
            before = len(rows)
            rows = [r for r in rows if r[1] != SUBSPAN_SLOT]
            n_subspan += before - len(rows)
        key = (animal[rid], tuple((t, k) for _, t, k in rows))
        if dedup:
            if key in seen:
                n_dup += 1
                continue
            seen.add(key)
        kept.append((rid, animal[rid], rows))
    return kept, {"subspan_rows_dropped": n_subspan, "duplicate_molecules_dropped": n_dup}


def main(a) -> int:
    per, animal = load(a.tokens)
    kept, stats = build(per, animal, not a.keep_subspan, not a.keep_duplicates)
    with open(a.out, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(HEADER)
        for rid, an, rows in kept:
            for j, (_, slot, tok) in enumerate(rows):
                w.writerow([rid, an, j, slot, tok])
    per_animal = collections.Counter(an for _, an, _ in kept)
    out = {"tokens_in": a.tokens, "molecules_in": len(per), "molecules_out": len(kept),
           "per_animal": dict(sorted(per_animal.items())),
           "subspan_slot_dropped": None if a.keep_subspan else SUBSPAN_SLOT,
           "deduplicated_within_animal": not a.keep_duplicates, **stats}
    json.dump(out, sys.stdout, indent=1)
    sys.stdout.write("\n")
    if a.stats:
        with open(a.stats, "w") as fh:
            json.dump(out, fh, indent=1)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tokens", required=True, help="tokens.tsv from build_vocab")
    p.add_argument("--out", required=True)
    p.add_argument("--stats")
    p.add_argument("--keep-subspan", action="store_true",
                   help="retain the loop slot. Reproduces the contaminated baseline only.")
    p.add_argument("--keep-duplicates", action="store_true",
                   help="retain clonal copies. Reproduces the contaminated baseline only.")
    return p


if __name__ == "__main__":
    raise SystemExit(main(build_parser().parse_args()))
