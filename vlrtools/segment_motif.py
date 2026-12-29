#!/usr/bin/env python3
"""Stage 2, primary annotator: molecules.tsv -> modules.tsv.

This is the arm that segment_pfam.py is compared against in Gate 2. It follows the
published procedure where the paper states one, and falls back to placement by
construction where it does not. Every such fallback is marked FALLBACK below and
carried in the output's `method` column, so a reviewer can see which boundaries rest
on a published motif and which rest on arithmetic.

What the paper states (verbatim motifs in ../CONTRACT.md):

  LRR1   30-residue sliding window from the end of SP to the CP; the 24 aa peptide at
         each step is aligned to xLxLxxNxxxxLxxxxFx with ClustalW; accept on identity
         at the 5 conserved residues (L, L, N, L, F) with at most 6 gaps.
  LRRv   from the end of LRR1 to the CP, any peptide of at least 15 aa aligning to
         xLxxLxxLxLx with an exact match at the conserved leucines and at most 10 gaps.
  loop   between CP and stalk, from +4 of the upstream conserved W to -3 of the
         downstream conserved C, i.e. Wxxx-loop-xxC.

What the paper does not state, and which is therefore FALLBACK here:

  LRR-NT, CP, SP have no motif at all, only length filters (31, 11, 21). They are placed
  by construction from the fixed lengths relative to anchors that do have motifs.
  LRR-CT itself has no motif; only its loop does. The module is taken as the span from
  the end of CP to the start of the stalk, and is accepted only if the loop schema is
  found inside it.

Two deliberate deviations from the paper, both of which a reviewer should weigh:

  1. ClustalW is not used. The LRR1 motif is a fixed-width 18-residue pattern and the
     acceptance rule is identity at 5 positions, so a gapped aligner buys nothing an
     ungapped scan does not, and it removes an unpinned dependency (the paper gives no
     ClustalW parameters). The gap caps the paper specifies (6 for LRR1, 10 for LRRv)
     therefore have no effect here; --max-gaps is accepted and recorded so the run is
     self-describing, but an ungapped scan can never exceed it. Reported in the stats as
     `aligner: ungapped-scan`.
  2. The paper prints its LRR1 acceptance predicate inverted ("detected LRR1 if the
     alignment did NOT result in identical residues with the 5 conserved aa"). Taken
     literally that accepts non-matching windows. We implement the negation, which is the
     only reading consistent with the discard step that follows it. This is an
     assumption, flagged here and in ../CONTRACT.md, not something the paper states.

The paper's own checkpoint counts for this stage, for validation: 507,227 molecules
survive LRR1 detection, 507,102 survive LRRv detection, 505,538 survive loop detection.
Those are full-library figures; on a slice, compare retention fractions, not counts.

Nothing in this file is taken from the paper except the motifs and those checkpoints.
No consensus sequence is invented anywhere: the four motifs in CONTRACT.md are the only
patterns used, and modules with no published motif are never matched by sequence.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
from typing import List, Optional, Tuple

from vlrtools.call_receptors import (
    LRR1_MOTIF,
    STALK_MAX_DIFF,
    STALK_MOTIF,
    best_motif_match,
)

LRRV_MOTIF = "xLxxLxxLxLx"  # Zia et al., Methods, "LRRV subunit detection"

# Fixed module lengths, from the paper's six length filters. Not inferred.
LEN_SP, LEN_LRR_NT, LEN_LRR1, LEN_LRRV, LEN_CP = 21, 31, 18, 24, 11

LRRV_MIN_PEPTIDE = 15  # "minimum length of 15 aa", Methods
LOOP_W_OFFSET, LOOP_C_OFFSET = 4, 3  # Wxxx-loop-xxC

OUTPUT_HEADER = [
    "read_id", "animal_bc", "slot_index", "slot_type", "start", "end", "aa_seq", "method",
]


def conserved_positions(motif: str) -> List[Tuple[int, str]]:
    """Positions in a motif that are not the wildcard 'x', with their required residue."""
    return [(i, c) for i, c in enumerate(motif) if c != "x"]


def matches_motif(peptide: str, motif: str) -> bool:
    """Exact identity at every non-wildcard position. Ungapped; see the deviation note."""
    if len(peptide) < len(motif):
        return False
    return all(peptide[i] == c for i, c in conserved_positions(motif))


def find_lrr1(protein: str, start: int, stop: int) -> Optional[int]:
    """Sliding window from `start` to `stop`; return the index of the first accepted LRR1.

    The paper scans a 30-residue window and aligns "the 24 aa resulting peptide". It does
    not state the stride, nor how the 24 aa is taken from the 30. We step one residue at a
    time and test the motif at the window's start, which is the only reading under which
    the reported boundary is the module's own start. Both choices are unstated in the
    paper and are fixed here.
    """
    for i in range(start, max(start, stop - len(LRR1_MOTIF)) + 1):
        if matches_motif(protein[i:i + 30], LRR1_MOTIF):
            return i
    return None


def find_lrrv_run(protein: str, start: int, stop: int) -> List[int]:
    """Tile LRRv modules from `start` up to `stop`.

    The paper searches "from the end of LRR1 to CP" for peptides of at least 15 aa
    matching the LRRv motif. Because the length filter fixes LRRv at 24 aa and the
    modules abut, we advance in 24 aa steps and require the motif at each step. A step
    that fails the motif ends the run; the remainder is left for the CP/LRR-CT logic.
    """
    # A greedy scan of the whole region was tried and reverted. It admits matches at
    # non-module positions in low-complexity sequence, and it moved the Gate 2 phase
    # distribution by under two points (mean LRRv 2.005 -> 2.037) while breaking eight
    # fixture tests. Both measured on the 10k-read slice; see work/gate2.json.
    #
    # The residual Gate 2 disagreement is NOT a bug in this function. The paper's rule is
    # exact identity at the conserved leucines, so this annotator rejects a module with a
    # substituted leucine while PF00560, being probabilistic, accepts it. That is a
    # strict-versus-tolerant difference between two annotators of different kinds, and it
    # is what the long tail of the phase distribution measures.
    out: List[int] = []
    i = start
    while i + LRRV_MIN_PEPTIDE <= stop:
        if not matches_motif(protein[i:i + LEN_LRRV], LRRV_MOTIF):
            break
        out.append(i)
        i += LEN_LRRV
    return out


def find_loop(protein: str, start: int, stop: int) -> Optional[Tuple[int, int, int, int]]:
    """Locate Wxxx-loop-xxC between `start` and `stop`.

    Returns (w_index, loop_start, loop_end, c_index) for the W/C pair that yields the
    longest loop, or None. The paper aligns this region against 50 template VLRs, which
    are not listed and not reproducible, so the schema is applied directly instead. That
    is a FALLBACK and is recorded as such.
    """
    best = None
    for w in range(start, stop):
        if protein[w] != "W":
            continue
        for c in range(w + LOOP_W_OFFSET + LOOP_C_OFFSET, stop):
            if protein[c] != "C":
                continue
            ls, le = w + LOOP_W_OFFSET, c - LOOP_C_OFFSET
            if le > ls and (best is None or le - ls > best[2] - best[1]):
                best = (w, ls, le, c)
    return best


def segment(protein: str) -> Tuple[List[dict], str]:
    """Annotate one molecule. Returns (modules, reason). Empty list means rejected."""
    # best_motif_match returns (distance, start), in that order.
    # The paper removes sequences "within 3 or more residue differences" of the stalk,
    # so acceptance is distance < STALK_MAX_DIFF, not <=.
    stalk_diff, stalk_i = best_motif_match(protein, STALK_MOTIF, STALK_MAX_DIFF)
    if stalk_i < 0 or stalk_diff >= STALK_MAX_DIFF:
        return [], "no_stalk"

    lrr1_i = find_lrr1(protein, 0, stalk_i)
    if lrr1_i is None:
        return [], "no_lrr1"
    if lrr1_i < LEN_SP + LEN_LRR_NT:
        # Stage 1 notes the forward primer occludes the ORF's first codons, so a short
        # N-terminus is expected and is not evidence of a malformed molecule. We cannot
        # place SP and LRR-NT by construction without the room for them, so we annotate
        # what fits and mark the molecule truncated rather than discarding it.
        truncated = True
    else:
        truncated = False

    lrrv = find_lrrv_run(protein, lrr1_i + LEN_LRR1, stalk_i)
    if not lrrv:
        return [], "no_lrrv"

    # CP and LRR-CT have no motif. CP is the 11 aa immediately after the last LRRv;
    # LRR-CT runs from the end of CP to the stalk. Both are FALLBACK placements.
    cp_i = lrrv[-1] + LEN_LRRV
    ct_i = cp_i + LEN_CP
    if ct_i >= stalk_i:
        return [], "no_room_for_ct"

    loop = find_loop(protein, ct_i, stalk_i)
    if loop is None:
        # This is the check Stage 1 cannot do. Without it, a molecule with a garbled
        # LRR-CT but an intact stalk reaches the vocabulary.
        return [], "no_loop"
    _, loop_s, loop_e, _ = loop

    mods: List[dict] = []
    add = lambda t, s, e, m: mods.append(
        {"slot_type": t, "start": s, "end": e, "aa_seq": protein[s:e], "method": m}
    )
    if not truncated:
        add("SP", lrr1_i - LEN_LRR_NT - LEN_SP, lrr1_i - LEN_LRR_NT, "fallback-length")
        add("LRR-NT", lrr1_i - LEN_LRR_NT, lrr1_i, "fallback-length")
    add("LRR1", lrr1_i, lrr1_i + LEN_LRR1, "motif")
    for s in lrrv:
        add("LRRv", s, s + LEN_LRRV, "motif")
    add("CP", cp_i, ct_i, "fallback-length")
    add("LRR-CT", ct_i, stalk_i, "fallback-span")
    add("loop", loop_s, loop_e, "motif-schema")
    add("stalk", stalk_i, len(protein), "motif")

    mods.sort(key=lambda m: m["start"])
    for k, m in enumerate(mods):
        m["slot_index"] = k
    return mods, "truncated" if truncated else "ok"


def run(in_path: str, out_path: str) -> dict:
    counts: collections.Counter = collections.Counter()
    lrrv_per_molecule: List[int] = []
    rows_out = 0
    with open(in_path, newline="") as fh, open(out_path, "w", newline="") as out:
        reader = csv.DictReader(fh, delimiter="\t")
        writer = csv.DictWriter(out, fieldnames=OUTPUT_HEADER, delimiter="\t",
                                extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for rec in reader:
            counts["molecules_in"] += 1
            mods, reason = segment(rec["aa_seq"])
            counts[reason] += 1
            if not mods:
                continue
            lrrv_per_molecule.append(sum(1 for m in mods if m["slot_type"] == "LRRv"))
            for m in mods:
                writer.writerow({**m, "read_id": rec["read_id"],
                                 "animal_bc": rec["animal_bc"]})
                rows_out += 1
    n = len(lrrv_per_molecule) or 1
    stats = {
        "aligner": "ungapped-scan",
        "molecules_in": counts["molecules_in"],
        "molecules_annotated": len(lrrv_per_molecule),
        "modules_out": rows_out,
        "rejected": {k: v for k, v in counts.items() if k.startswith("no_")},
        # Truncated molecules ARE annotated, without SP and LRR-NT. Stage 1 notes the
        # forward primer occludes the ORF's first codons, so this is expected and is not
        # a rejection.
        "annotated_without_sp_and_nt": counts["truncated"],
        "lrrv_per_molecule_mean": round(sum(lrrv_per_molecule) / n, 4),
        "lrrv_per_molecule_hist": dict(sorted(collections.Counter(lrrv_per_molecule).items())),
        "paper_reference": {
            "lrrv_mean": 2.17,
            "note": "Zia et al. report a mean of 2.17 LRRv per molecule, mode two. Their "
                    "count appears to include the terminal LRRve, which this annotator "
                    "does not separate. See CONTRACT.md.",
        },
    }
    return stats


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="in_path", required=True, help="molecules.tsv from stage 1")
    p.add_argument("--out", dest="out_path", required=True, help="modules.tsv")
    p.add_argument("--stats", help="write a JSON stats file here")
    p.add_argument("--max-gaps", type=int, default=6,
                   help="recorded for provenance only; the scan is ungapped so this "
                        "cannot bind. See the deviation note in the module docstring.")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    stats = run(args.in_path, args.out_path)
    stats["max_gaps_recorded"] = args.max_gaps
    if args.stats:
        with open(args.stats, "w") as fh:
            json.dump(stats, fh, indent=1)
    json.dump(stats, sys.stdout, indent=1)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
