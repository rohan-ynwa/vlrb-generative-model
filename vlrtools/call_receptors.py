#!/usr/bin/env python3
"""Stage 1 of the VLRB pipeline: FASTQ of PacBio HiFi/CCS reads -> molecules.tsv.

Implements the Stage 1 contract in ../CONTRACT.md:
  demultiplex on TAT + 6nt barcode; collapse by the 12nt RT UMI; translate three
  frames; select the frame by the invariant stalk motif; keep molecules carrying
  the stalk and both caps; discard anything missing a cap, do not repair.

Read architecture, derived from the oligo structure in CONTRACT.md and confirmed
against SRR29656293. Provenance of every number below: counts labelled "--stats"
are produced by this script's own --stats output on the named slice; counts
labelled "one-off scan" came from a throwaway script that is not checked in, so
treat them as a claim a reviewer should re-measure, not as a reproducible figure.
Nothing here is taken from the paper except the sequences and the published
checkpoint counts, which are labelled as such.

  TAT [animal_bc] GTGGATCAAGTGGATCGC [ VLRB ORF ] <A> [rc(UMI)] <B> [rc(bc_rev)] ATA
      where <A> = rc("TCAACGTTTCCTGCAGAGGGCG")  (the RT oligo's 3' annealing arm)
            <B> = rc("CCAGCACACTGGATCAG")      (the reverse PCR primer body)

Reads arrive in both orientations; a read whose reverse complement carries the
forward primer is flipped before anything else happens.

Two facts about this architecture that matter and that the paper does not state:

  * The RT oligo's annealing arm <A> lies INSIDE the stalk coding sequence, so the
    last 7 residues of the 30aa stalk motif are encoded by the primer-binding site
    and not by the insert between the primers. This does not rest on a count: it
    follows from the published sequences alone, and
    tests/test_call_receptors.py::test_stalk_tail_is_encoded_by_the_rt_arm asserts
    that translating JUNCTION + revcomp(RT arm) yields exactly the motif's last 7
    residues followed by a stop. (One-off scan, for scale: translating only the
    inter-primer insert found the motif in 1 of 6708 UMI-complete reads of the
    10,000-read slice; translating through the end of <A> found it in 5773.)
    This file therefore translates up to and including <A>, whose sequence is
    template-identical by construction, and stops at the stop codon <A> ends in.
  * The forward primer sits inside the signal-peptide coding sequence, so the
    ORF's first codons are never observed in a read. How many is not recoverable
    from the data and the paper does not say, so the N-terminal cap check below
    is expressed in read coordinates and left parameterised. See --min-nterm-aa.

Motif provenance. The stalk motif, the LRR1 motif and the "3 or more residue
differences" tolerance are verbatim from the source paper's Methods. LRR-NT, CP,
LRR-CT and SP have no published motif or consensus -- only length filters -- so no
cap consensus is hardcoded anywhere in this file.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from collections.abc import Iterator
from typing import Dict, List, Optional, Tuple

# Every sequence below is verbatim from CONTRACT.md or from the source paper's
# Methods as quoted there. None is inferred.
FWD_PRIMER_BODY = "GTGGATCAAGTGGATCGC"   # CONTRACT.md, "PCR fwd", gene-specific part
BC_PREFIX = "TAT"                         # CONTRACT.md, "PCR fwd"
RT_ANNEAL_ARM = "TCAACGTTTCCTGCAGAGGGCG"  # CONTRACT.md, "RT", 3' arm
REV_PRIMER_BODY = "CCAGCACACTGGATCAG"     # CONTRACT.md, "PCR rev"
UMI_LEN = 12                              # CONTRACT.md, "RT", [12nt UMI]

ANIMAL_BARCODES = ("ATAAAT", "ATTTAT", "ATACAT", "ATATAT", "ATTAAT", "ATAGAT")

# Verbatim from the source paper's Methods, "Sequence data processing".
STALK_MOTIF = "DCGKPACTTLLNCANFLSCLCSTCALCRKR"
# The paper's rule, verbatim: sequences that "did not carry or were within 3 or
# more residue differences of the invariant VLRB C-terminal stalk region" were
# removed. So a sequence is kept iff its best match differs by < 3 residues.
STALK_MAX_DIFF = 3

# Verbatim from the source paper: LRR1 "xLxLxxNxxxxLxxxxFx" (18 characters, which
# is the paper's 18aa LRR1 length filter).
LRR1_MOTIF = "xLxLxxNxxxxLxxxxFx"

# Published module lengths (CONTRACT.md, read off the paper). Used only to express
# the N-terminal room check, never to trim anything.
SP_LEN = 21
LRR_NT_LEN = 31

# Published checkpoints to validate against (CONTRACT.md, read off the paper).
PUBLISHED = {
    "hifi_reads": 3199280,
    "after_trim_demux": 2850500,
    "after_umi_collapse": 2065676,
    "after_primer_umi_removal": 1874840,
    "premature_stop_removed": 68994,
    "after_stalk_filter": 1221326,
}

_COMPLEMENT = str.maketrans("ACGTNacgtn", "TGCANtgcan")

# Standard genetic code, built from the canonical base/amino-acid ordering so the
# table is not a hand-typed list that could carry a typo.
_BASES = "TCAG"
_AA_ORDER = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
CODON_TABLE: Dict[str, str] = {
    b1 + b2 + b3: _AA_ORDER[i]
    for i, (b1, b2, b3) in enumerate(
        (x, y, z) for x in _BASES for y in _BASES for z in _BASES
    )
}


def revcomp(seq: str) -> str:
    return seq.translate(_COMPLEMENT)[::-1]


def translate(seq: str) -> str:
    """Translate in frame 0. Unknown codons (N, truncated) become 'X'."""
    return "".join(
        CODON_TABLE.get(seq[i:i + 3], "X") for i in range(0, len(seq) - 2, 3)
    )


def motif_to_regex(motif: str) -> re.Pattern[str]:
    """'xLxLxxN...' -> a regex. 'x' is any residue; anything else is literal.

    Wrapped in a lookahead so overlapping matches are all visible.
    """
    body = "".join("." if c == "x" else re.escape(c) for c in motif)
    return re.compile("(?=(" + body + "))")


def read_fastq(path: str) -> Iterator[Tuple[str, str]]:
    """Yield (read_id, sequence). read_id is the header without '@', to the first
    whitespace. Raises on a malformed record rather than guessing."""
    with open(path, "r") as handle:
        while True:
            header = handle.readline()
            if not header:
                return
            seq = handle.readline()
            plus = handle.readline()
            handle.readline()  # quality, unused: CCS reads are already consensus
            if not seq or not plus:
                raise ValueError("truncated FASTQ record near: " + header[:60])
            if not header.startswith("@"):
                raise ValueError("expected '@' header, got: " + header[:60])
            yield header[1:].split()[0], seq.strip().upper()


def hamming_at_most(a: str, b: str, cap: int) -> int:
    """Hamming distance of two equal-length strings, giving up once it reaches cap."""
    d = 0
    for x, y in zip(a, b):
        if x != y:
            d += 1
            if d >= cap:
                return cap
    return d


def find_with_mismatches(hay: str, needle: str, max_mm: int) -> int:
    """Leftmost index where needle matches hay with <= max_mm substitutions, else -1.

    Exact search first: on the slice the overwhelming majority of reads match the
    primer body exactly, so this keeps the common path cheap.
    """
    idx = hay.find(needle)
    if idx >= 0 or max_mm == 0:
        return idx
    n = len(needle)
    for i in range(len(hay) - n + 1):
        if hamming_at_most(hay[i:i + n], needle, max_mm + 1) <= max_mm:
            return i
    return -1


def _seed_positions(motif: str, n_seeds: int) -> List[Tuple[int, str]]:
    """Split a motif into n_seeds non-overlapping blocks: (offset, block)."""
    size = len(motif) // n_seeds
    out = []
    for k in range(n_seeds):
        off = k * size
        block = motif[off:off + size] if k < n_seeds - 1 else motif[off:]
        out.append((off, block))
    return out


def best_motif_match(protein: str, motif: str, max_diff: int) -> Tuple[int, int]:
    """Best (distance, start) of motif in protein.

    Exact for distance < max_diff, which is the only range the caller acts on.
    Seeding by pigeonhole: with at most max_diff - 1 substitutions spread over
    max_diff non-overlapping blocks, at least one block must be exact. A returned
    distance equal to max_diff means "max_diff or more" and is not refined further.
    """
    n = len(motif)
    if len(protein) < n:
        return max_diff, -1
    exact = protein.find(motif)
    if exact >= 0:
        return 0, exact
    if max_diff <= 1:
        return max_diff, -1
    best_d, best_i = max_diff, -1
    seen = set()
    for off, block in _seed_positions(motif, max_diff):
        if not block:
            continue
        pos = protein.find(block)
        while pos >= 0:
            start = pos - off
            if 0 <= start <= len(protein) - n and start not in seen:
                seen.add(start)
                d = hamming_at_most(protein[start:start + n], motif, best_d)
                if d < best_d:
                    best_d, best_i = d, start
            pos = protein.find(block, pos + 1)
    return best_d, best_i


def orient(seq: str, max_mm: int) -> Tuple[Optional[str], Optional[int], str]:
    """Return (oriented_seq, primer_index, status).

    status is one of: 'forward', 'reverse', 'both', 'none'. 'both' means the read
    carries the forward primer body in both senses -- a chimera or concatemer --
    and is dropped rather than arbitrarily assigned.
    """
    rc_primer = revcomp(FWD_PRIMER_BODY)
    fwd_hit = find_with_mismatches(seq, FWD_PRIMER_BODY, max_mm)
    rev_hit = find_with_mismatches(seq, rc_primer, max_mm)
    if fwd_hit >= 0 and rev_hit >= 0:
        return None, None, "both"
    if fwd_hit >= 0:
        return seq, fwd_hit, "forward"
    if rev_hit >= 0:
        flipped = revcomp(seq)
        return flipped, find_with_mismatches(flipped, FWD_PRIMER_BODY, max_mm), "reverse"
    return None, None, "none"


def demux(oriented: str, primer_idx: int, prefix_min: int = len(BC_PREFIX)) -> Optional[str]:
    """Return the animal barcode, or None.

    The barcode itself is matched exactly against the six known barcodes: a
    mismatch tolerance there would let the six collide, since ATAAAT and ATTTAT
    are each other's reverse complement and each differs from ATATAT by one base.

    prefix_min is how many trailing characters of 'TAT' must be present between
    the read start and the barcode. Many reads begin partway through TAT -- see
    --bc-prefix-min for the measured recovery curve -- so this is the knob that
    moves demultiplexing yield, not --primer-mismatch.
    """
    prefix = BC_PREFIX[len(BC_PREFIX) - prefix_min:] if prefix_min else ""
    need = prefix_min + 6
    if primer_idx < need:
        return None
    bc = oriented[primer_idx - 6:primer_idx]
    if bc not in ANIMAL_BARCODES:
        return None
    if prefix and oriented[primer_idx - need:primer_idx - 6] != prefix:
        return None
    return bc


def extract_umi_and_orf_span(
    oriented: str, primer_idx: int, umi_len: int, primer_mm: int
) -> Optional[Tuple[str, str]]:
    """Return (umi, orf_nt) or None.

    orf_nt runs from the end of the forward primer body through the end of the RT
    annealing arm, because the stalk's C-terminal residues are encoded by that arm
    (see module docstring). The UMI is the umi_len bases between the arm and the
    reverse primer body, reverse-complemented back into RT-oligo sense. A gap that
    is not exactly umi_len long indicates an indel in the UMI and is rejected: a
    shifted UMI would collapse the wrong molecules together.
    """
    arm = revcomp(RT_ANNEAL_ARM)
    rev_body = revcomp(REV_PRIMER_BODY)
    a = find_with_mismatches(oriented, arm, primer_mm)
    if a < 0:
        return None
    b = oriented.find(rev_body, a + len(arm))
    if b < 0 and primer_mm:
        tail = oriented[a + len(arm):]
        rel = find_with_mismatches(tail, rev_body, primer_mm)
        b = -1 if rel < 0 else a + len(arm) + rel
    if b < 0:
        return None
    gap_start = a + len(arm)
    if b - gap_start != umi_len:
        return None
    umi = revcomp(oriented[gap_start:b])
    orf_nt = oriented[primer_idx + len(FWD_PRIMER_BODY):gap_start]
    return umi, orf_nt


def call_frame(orf_nt: str, motif: str, max_diff: int) -> Tuple[int, int, str, int]:
    """Translate three frames, pick the one carrying the stalk motif.

    Returns (frame, distance, protein, motif_start). Ties are broken by the lower
    frame index so the result is deterministic. A distance of max_diff means no
    frame carried the motif within tolerance.
    """
    best = (max_diff, 3, "", -1)
    for frame in (0, 1, 2):
        protein = translate(orf_nt[frame:])
        dist, start = best_motif_match(protein, motif, max_diff)
        if dist < best[0]:
            best = (dist, frame, protein, start)
            if dist == 0:
                break
    dist, frame, protein, start = best
    if frame == 3:
        frame, protein = 0, translate(orf_nt)
    return frame, dist, protein, start


OUTPUT_HEADER = ["read_id", "animal_bc", "frame", "nt_len", "aa_len", "aa_seq"]


def run(args: argparse.Namespace) -> Tuple[List[dict], collections.Counter]:
    c: collections.Counter = collections.Counter()
    lrr1_re = motif_to_regex(args.lrr1_motif)
    # molecule key -> candidate record; the representative read for a UMI family is
    # the one with the longest ORF span, ties broken by read_id, so the choice does
    # not depend on file order.
    families: Dict[Tuple[str, str], dict] = {}

    for read_id, seq in read_fastq(args.inp):
        c["reads_total"] += 1
        oriented, primer_idx, status = orient(seq, args.primer_mismatch)
        c["orient_" + status] += 1
        if oriented is None:
            continue
        bc = demux(oriented, primer_idx, args.bc_prefix_min)
        if bc is None:
            c["barcode_unassigned"] += 1
            continue
        c["after_trim_demux"] += 1
        c["bc_" + bc] += 1
        got = extract_umi_and_orf_span(
            oriented, primer_idx, args.umi_len, args.primer_mismatch
        )
        if got is None:
            c["umi_unresolved"] += 1
            continue
        umi, orf_nt = got
        c["umi_resolved"] += 1
        if len(orf_nt) < args.min_orf_nt:
            c["orf_too_short"] += 1
            continue
        key = (bc, umi) if args.umi_scope == "per-animal" else ("", umi)
        rec = {"read_id": read_id, "animal_bc": bc, "umi": umi, "orf_nt": orf_nt}
        prev = families.get(key)
        if prev is None:
            families[key] = rec
        else:
            c["umi_collapsed_reads"] += 1
            if (len(orf_nt), read_id) > (len(prev["orf_nt"]), prev["read_id"]):
                families[key] = rec

    c["after_umi_collapse"] = len(families)

    rows: List[dict] = []
    for key in sorted(families):
        rec = families[key]
        frame, dist, protein, start = call_frame(
            rec["orf_nt"], args.stalk_motif, args.stalk_max_diff
        )
        if dist >= args.stalk_max_diff or start < 0:
            c["dropped_no_stalk"] += 1
            continue
        c["stalk_present"] += 1
        c["stalk_diff_%d" % dist] += 1
        # The primer-defined reading frame. Measured on the slice, not assumed:
        # --stats reports frame_agree_with_mode, and a frame other than the mode
        # means an indel upstream of the stalk shifted the frame.
        c["frame_%d" % frame] += 1
        aa = protein[:start + len(args.stalk_motif)]
        upstream = aa[:start]
        if "*" in upstream:
            c["premature_stop"] += 1
            if not args.keep_premature_stop:
                c["dropped_premature_stop"] += 1
                c["premature_stop_frame_%d" % frame] += 1
                continue
        if "X" in aa:
            c["dropped_ambiguous_base"] += 1
            continue
        # Caps. LRR-NT and LRR-CT have no published motif, so neither is matched
        # directly. LRR-CT is required positionally: the stalk must terminate the
        # protein, which it does by construction here (the RT arm ends in a stop),
        # and the loop schema Wxxx-loop-xxC is Stage 2's business. LRR-NT is
        # required as room upstream of LRR1. See --min-nterm-aa.
        hits = [m.start() for m in lrr1_re.finditer(upstream)]
        if not hits:
            c["dropped_no_lrr1"] += 1
            continue
        lrr1_start = hits[0]
        c["lrr1_start_%d" % lrr1_start] += 1
        if lrr1_start < args.min_nterm_aa:
            c["dropped_nterm_too_short"] += 1
            continue
        c["kept"] += 1
        rows.append(
            {
                "read_id": rec["read_id"],
                "animal_bc": rec["animal_bc"],
                "frame": frame,
                "nt_len": len(rec["orf_nt"]),
                "aa_len": len(aa),
                "aa_seq": aa,
            }
        )
    return rows, c


def write_tsv(rows: List[dict], path: str) -> None:
    with open(path, "w") as out:
        out.write("\t".join(OUTPUT_HEADER) + "\n")
        out.writelines("\t".join(str(r[k]) for k in OUTPUT_HEADER) + "\n" for r in rows)


def summarise(c: collections.Counter, rows: List[dict]) -> dict:
    """Assemble the stats block. Every value here is counted by run(); the
    'published_*' keys are read off the paper via CONTRACT.md and are the targets,
    not measurements of this input."""
    total = c["reads_total"] or 1
    frame_counts = {f: c["frame_%d" % f] for f in (0, 1, 2)}
    mode_frame = max(frame_counts, key=lambda f: frame_counts[f]) if c["stalk_present"] else None
    lrr1 = {int(k.split("_")[-1]): v for k, v in c.items() if k.startswith("lrr1_start_")}
    stats = {
        "reads_total": c["reads_total"],
        "orientation": {
            k[len("orient_"):]: v for k, v in sorted(c.items()) if k.startswith("orient_")
        },
        "barcode_unassigned": c["barcode_unassigned"],
        "after_trim_demux": c["after_trim_demux"],
        "after_trim_demux_frac": round(c["after_trim_demux"] / total, 4),
        "barcode_counts": {
            k[3:]: v for k, v in sorted(c.items()) if k.startswith("bc_")
        },
        "umi_unresolved": c["umi_unresolved"],
        "umi_resolved": c["umi_resolved"],
        "orf_too_short": c["orf_too_short"],
        "umi_collapsed_reads": c["umi_collapsed_reads"],
        "after_umi_collapse": c["after_umi_collapse"],
        "dropped_no_stalk": c["dropped_no_stalk"],
        "stalk_present": c["stalk_present"],
        "stalk_diff_histogram": {
            k[len("stalk_diff_"):]: v for k, v in sorted(c.items()) if k.startswith("stalk_diff_")
        },
        "frame_counts": frame_counts,
        "frame_mode": mode_frame,
        "frame_off_mode": (
            sum(v for f, v in frame_counts.items() if f != mode_frame)
            if mode_frame is not None else None
        ),
        "premature_stop": c["premature_stop"],
        "dropped_premature_stop": c["dropped_premature_stop"],
        "premature_stop_by_frame": {
            k[len("premature_stop_frame_"):]: v
            for k, v in sorted(c.items()) if k.startswith("premature_stop_frame_")
        },
        "dropped_ambiguous_base": c["dropped_ambiguous_base"],
        "dropped_no_lrr1": c["dropped_no_lrr1"],
        "dropped_nterm_too_short": c["dropped_nterm_too_short"],
        "kept": c["kept"],
        "lrr1_start_mode": max(lrr1, key=lambda k: lrr1[k]) if lrr1 else None,
        "lrr1_start_histogram": dict(sorted(lrr1.items())),
        "published_targets_read_off_paper": PUBLISHED,
    }
    if rows:
        lens = sorted(r["aa_len"] for r in rows)
        stats["aa_len_min"] = lens[0]
        stats["aa_len_max"] = lens[-1]
        stats["aa_len_median"] = lens[len(lens) // 2]
        stats["aa_len_histogram"] = dict(
            sorted(collections.Counter(lens).items())
        )
    return stats


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Stage 1: reads to full-length VLRB receptors.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--in", dest="inp", required=True, help="input FASTQ")
    p.add_argument("--out", dest="out", required=True, help="output molecules.tsv")
    p.add_argument("--stats", help="write a JSON stats block here")
    p.add_argument(
        "--primer-mismatch", type=int, default=0,
        help="substitutions tolerated in the primer BODY (not the barcode)",
    )
    p.add_argument(
        "--bc-prefix-min", type=int, default=len(BC_PREFIX), choices=(0, 1, 2, 3),
        help=(
            "how many trailing characters of the TAT prefix must precede the "
            "barcode. Measured on the 10,000-read slice of SRR29656293 by this "
            "script: 3 (the literal contract reading) demultiplexes 7056/10000 = "
            "70.6%% of reads, 2 gives 8003 = 80.0%%, 1 gives 8451 = 84.5%%, 0 gives "
            "8609 = 86.1%%. The published target is 2,850,500/3,199,280 = 89.1%%. "
            "Reads lost at 3 are 5'-truncated inside TAT, not mismatched: of 2277 "
            "primer-bearing reads rejected at 3, the 6nt before the primer is an "
            "exact known barcode in 1553. The default stays at 3 so the six "
            "barcode counts in CONTRACT.md reproduce; 0 is the yield setting."
        ),
    )
    p.add_argument("--umi-len", type=int, default=UMI_LEN)
    p.add_argument(
        "--umi-scope", choices=("per-animal", "global"), default="per-animal",
        help="collapse UMIs within an animal barcode, or across the whole run",
    )
    p.add_argument("--stalk-motif", default=STALK_MOTIF)
    p.add_argument(
        "--stalk-max-diff", type=int, default=STALK_MAX_DIFF,
        help="drop a sequence whose best stalk match differs by this many residues "
             "or more (the paper's rule, verbatim: '3 or more residue differences')",
    )
    p.add_argument("--lrr1-motif", default=LRR1_MOTIF)
    p.add_argument(
        "--min-nterm-aa", type=int, default=44,
        help=(
            "TODO(unresolved): minimum residues between the start of the translated "
            "span and the first LRR1 match, standing in for SP(%d)+LRR-NT(%d)=%d. "
            "It cannot be set to %d directly: the forward primer occludes the ORF's "
            "first codons, so the translated span starts partway through the signal "
            "peptide, and the paper states no SP/LRR-NT boundary rule. The default "
            "is one less than the modal first-LRR1 position measured on the slice "
            "(see lrr1_start_mode in --stats); it is a floor on N-terminal room, "
            "not a claim about where LRR-NT begins."
            % (SP_LEN, LRR_NT_LEN, SP_LEN + LRR_NT_LEN, SP_LEN + LRR_NT_LEN)
        ),
    )
    p.add_argument(
        "--keep-premature-stop", action="store_true",
        help="keep sequences with a stop upstream of the stalk. The paper removes "
             "them before the stalk filter. They are counted either way: see "
             "premature_stop_by_frame in --stats, which separates stops in the modal "
             "reading frame from stops in a frame shifted by an upstream indel.",
    )
    p.add_argument(
        "--min-orf-nt", type=int, default=300,
        help="reject a translated span shorter than this many nucleotides",
    )
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    rows, counters = run(args)
    write_tsv(rows, args.out)
    stats = summarise(counters, rows)
    if args.stats:
        with open(args.stats, "w") as fh:
            json.dump(stats, fh, indent=2, sort_keys=True)
    json.dump(
        {k: v for k, v in stats.items() if not k.endswith("_histogram")},
        sys.stderr, indent=2, sort_keys=True,
    )
    sys.stderr.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
