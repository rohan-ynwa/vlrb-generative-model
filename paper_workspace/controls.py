#!/usr/bin/env python3
"""Every control the manuscript reports, computed from the repository.

These existed only as ad-hoc commands. A reviewer auditing the paper has to be able to
regenerate each one, so they live here. The key names match the claim table in
01_outline_and_evidence_map.md.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import statistics as st

import numpy as np

BARCODES = ["ATAAAT", "ATTTAT", "ATACAT", "ATATAT", "ATTAAT", "ATAGAT"]
HIFI_ERROR_RATES = (0.001, 0.003, 0.01)   # PacBio HiFi per-base substitution, literature range
NULL_SEEDS = 5


def barcode_misassignment() -> dict:
    """What fraction of reads land in the wrong animal, and why it is silent.

    The barcode set has minimum Hamming distance 1 over two varying positions, so a single
    substitution can turn one animal's barcode into another's VALID barcode. Stage 1
    demultiplexes on exact match, so a substitution either discards the read or
    misassigns it; there is no error state in between and nothing downstream can flag it.
    """
    varying = [i for i in range(6) if len({b[i] for b in BARCODES}) > 1]
    hits = tries = 0
    for b in BARCODES:
        for i in varying:
            for alt in "ACGT":
                if alt == b[i]:
                    continue
                tries += 1
                if b[:i] + alt + b[i + 1:] in BARCODES:
                    hits += 1
    collide = hits / tries
    rows = {}
    for e in HIFI_ERROR_RATES:
        p_err = 1 - (1 - e) ** len(varying)
        rows[f"per_base_{e}"] = {"p_error_in_critical_bases": p_err,
                                 "p_misassigned": p_err * collide}
    return {"varying_positions": varying,
            "min_hamming_distance": 1,
            "substitutions_at_varying_positions_giving_another_valid_barcode": collide,
            "by_error_rate": rows,
            "note": "misassignment mixes animals, so it makes them look MORE alike; it "
                    "inflates apparent cross-animal agreement rather than creating the "
                    "within-animal effect"}


def clonality_by_arm(mod_withstops: str, mod_filtered: str) -> dict:
    """Clonal inflation in the productive and stop-carrying arms.

    The stop-carrying contrast is only conservative if the productive arm is the MORE
    clonally inflated of the two. Cells that cannot make protein are not expected to have
    expanded, so this checks rather than assumes it.
    """
    productive = set()
    with open(mod_filtered) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            productive.add(r["read_id"])
    mol, animal = collections.defaultdict(list), {}
    with open(mod_withstops) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            mol[r["read_id"]].append((int(r["slot_index"]), r["aa_seq"]))
            animal[r["read_id"]] = r["animal_bc"]
    arms = {"productive": collections.Counter(), "stop_carrying": collections.Counter()}
    for rid, rows in mol.items():
        rows.sort()
        key = (animal[rid], tuple(s for _, s in rows))
        arms["productive" if rid in productive else "stop_carrying"][key] += 1
    out = {}
    for name, c in arms.items():
        n, d = sum(c.values()), len(c)
        out[name] = {"molecules": n, "distinct": d, "molecules_per_distinct": n / d,
                     "largest_clone": max(c.values()),
                     "inverse_simpson_effective_n": 1 / sum((v / n) ** 2 for v in c.values())}
    ratio = out["productive"]["molecules_per_distinct"] / out["stop_carrying"]["molecules_per_distinct"]
    out["inflation_ratio_productive_over_stop"] = ratio
    out["contrast_is_conservative"] = ratio > 1
    return out


def observed_pairs(tokens_tsv: str) -> set:
    """Distinct adjacent LRRv token pairs observed in the repertoire."""
    mol = collections.defaultdict(list)
    with open(tokens_tsv) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["slot_type"] == "LRRv":
                mol[r["read_id"]].append((int(r["slot_index"]), int(r["token_id"])))
    pairs = set()
    for v in mol.values():
        v.sort()
        toks = [t for _, t in v]
        pairs.update((toks[i], toks[i + 1]) for i in range(len(toks) - 1))
    return pairs


def cassette_shuffled_null(cassette_module_lists, observed_pairs, reps=200, seed=0) -> dict:
    """Does the cassette classification detect linkage, or only module frequency?

    Reassign which modules sit in which cassette, holding cassette sizes and the module
    pool fixed, then recount how many observed adjacent pairs fall inside a cassette. If a
    random reassignment captures as many, the classification is reading frequency and the
    elevation inside cassettes means nothing.
    """
    def within(lists):
        w = set()
        for c in lists:
            for i in range(len(c) - 1):
                w.add((c[i], c[i + 1]))
        return w

    pool = [t for c in cassette_module_lists for t in c]
    sizes = [len(c) for c in cassette_module_lists]
    real = {p for p in observed_pairs if p in within(cassette_module_lists)}
    rng = np.random.default_rng(seed)
    counts = []
    for _ in range(reps):
        pl = list(pool)
        rng.shuffle(pl)
        shuf, i = [], 0
        for s in sizes:
            shuf.append(pl[i:i + s])
            i += s
        counts.append(len({p for p in observed_pairs if p in within(shuf)}))
    mean, sd = st.mean(counts), st.stdev(counts)
    return {"real_observed_within_cassette_pairs": len(real),
            "null_mean": mean, "null_sd": sd, "replicates": reps,
            "sd_above_null": (len(real) - mean) / sd if sd else float("nan"),
            "verdict": "detects linkage" if sd and (len(real) - mean) / sd > 3
                       else "indistinguishable from frequency"}


def main(a) -> int:
    out = {"commit_note": "regenerate with: python paper_workspace/controls.py"}
    out["barcode_misassignment"] = barcode_misassignment()

    if a.mod_withstops and a.mod_filtered:
        out["clonality_by_arm"] = clonality_by_arm(a.mod_withstops, a.mod_filtered)

    if a.cassette_lists and a.tokens:
        with open(a.cassette_lists) as fh:
            lists = [[tuple(m) if isinstance(m, list) else m for m in c] for c in json.load(fh)]
        out["cassette_shuffled_null"] = cassette_shuffled_null(lists, observed_pairs(a.tokens))

    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)

    b = out["barcode_misassignment"]
    print("BARCODE MISASSIGNMENT")
    print(f"  varying positions {b['varying_positions']}, min Hamming distance 1")
    print(f"  {b['substitutions_at_varying_positions_giving_another_valid_barcode']:.0%} of "
          f"substitutions at those positions give another VALID barcode")
    for k, v in b["by_error_rate"].items():
        print(f"  {k:18} -> misassigned {v['p_misassigned']:.4%}")
    if "clonality_by_arm" in out:
        c = out["clonality_by_arm"]
        print("\nCLONAL INFLATION BY ARM")
        for arm in ("productive", "stop_carrying"):
            d = c[arm]
            print(f"  {arm:14} {d['molecules']:>9,} mol  {d['distinct']:>9,} distinct  "
                  f"{d['molecules_per_distinct']:.3f} per distinct  "
                  f"inv-Simpson {d['inverse_simpson_effective_n']:,.0f}")
        print(f"  productive carries {c['inflation_ratio_productive_over_stop']:.2f}x more "
              f"inflation -> contrast is {'conservative' if c['contrast_is_conservative'] else 'ANTI-conservative'}")
    if "cassette_shuffled_null" in out:
        n = out["cassette_shuffled_null"]
        print("\nCASSETTE-SHUFFLED NULL")
        print(f"  observed within-cassette pairs {n['real_observed_within_cassette_pairs']} "
              f"against null {n['null_mean']:.1f} (SD {n['null_sd']:.1f}, "
              f"{n['replicates']} reps) -> {n['sd_above_null']:.2f} SD, {n['verdict']}")
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mod-withstops", help="modules.tsv built WITHOUT the stop filter")
    p.add_argument("--mod-filtered", help="modules.tsv built WITH the registered filter")
    p.add_argument("--cassette-lists", help="JSON list of per-cassette module-token lists")
    p.add_argument("--tokens", help="tokens TSV the observed adjacent pairs are counted from")
    p.add_argument("--out", default="paper_workspace/results_controls.json")
    raise SystemExit(main(p.parse_args()))
