#!/usr/bin/env python3
"""Stage 3: modules.tsv -> tokens.tsv + vocab.tsv, with the vocabulary chosen by rule.

The rule is fixed in the proposal and is applied here unchanged: select the finest
threshold, meaning the largest tau, satisfying OOV(tau) <= 0.05 and m(tau) >= 50, where
m is the MEDIAN tokens per type on the training animals and OOV is the fraction of
validation module tokens absent from the vocabulary. Applied per slot type, so the
well-sampled slots keep their resolution and only the starved ones are coarsened. If no
threshold satisfies both, or the selected vocabulary falls below 100 types, the slot is
reported uninformative.

CLUSTERING. The paper uses CD-HIT; the proposal names MMseqs2. Neither is installed here
and both are greedy incremental clusterers, so this implements the same algorithm
directly: sort by decreasing length then lexically for determinism, walk the list, and
assign each sequence to the first existing representative within the identity threshold,
otherwise open a new cluster.

Identity is computed ungapped over equal-length sequences, which is exact for the five
slot types the paper's own length filters fix (LRR-NT 31, LRR1 18, LRRv 24, CP 11, and
SP 21). Sequences of different length within a slot type never join the same cluster
here. That is a real deviation and it can only SPLIT clusters, never merge them, so it
inflates the type count for the two variable-length slots, LRR-CT and the loop. Those two
are reported separately so the inflation is visible, and the primary endpoint is
dominated by LRRv, which is fixed-length. Stated rather than hidden.

Thresholds are the paper's candidate set: 65, 70, 75, 85, 95 and 100 percent.
"""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import json
import statistics
import sys
from collections.abc import Sequence
from typing import Dict, List, Optional, Tuple

THRESHOLDS = (0.65, 0.70, 0.75, 0.85, 0.95, 1.00)
OOV_MAX = 0.05          # fixed in the proposal
MEDIAN_MIN = 50         # fixed in the proposal
MIN_TYPES = 100         # below this the slot is reported uninformative

# --- amended criterion, frozen 2026-12-26, see CONTRACT.md -------------------------
# The registered rule's median statistic was shown mis-specified on this data BEFORE any
# endpoint was computed, on training animals only. The amendment changes the statistic
# and invents no constant. COVERAGE_MIN is 1 - OOV_MAX: proposal.tex fixed OOV <= 0.05
# as the tolerable share of token mass the model cannot use, and training mass sitting in
# types too rare to learn from is the same failure class seen from the other side, so it
# carries the same tolerance. COVERAGE_MIN was NOT derived from any measured value.
# MEDIAN_MIN's 50 survives unchanged as the cut point inside the coverage statistic.
COVERAGE_MIN = 1.0 - OOV_MAX          # 0.95
COVERAGE_CUT = MEDIAN_MIN             # 50

# Annotated then excluded from scoring, per the contract.
EXCLUDED = ("SP", "stalk")

TOKENS_HEADER = ["read_id", "animal_bc", "slot_index", "slot_type", "token_id"]
VOCAB_HEADER = ["token_id", "slot_type", "representative_aa", "n_train_tokens"]


def identity(a: str, b: str) -> float:
    """Ungapped identity. Different lengths never cluster; see the module docstring."""
    if len(a) != len(b):
        return 0.0
    if not a:
        return 1.0
    return sum(x == y for x, y in zip(a, b)) / len(a)


def _kmer_params(threshold: float, L: int, k: int = 5) -> Tuple[int, int]:
    """Return (k, min_shared_kmers) for a pigeonhole prefilter, or (0, 0) to disable.

    A sequence within `threshold` identity of a representative differs in at most
    m = floor(L * (1 - threshold)) positions. Each mismatch destroys at most k of the
    L - k + 1 overlapping k-mers, so a true match shares at least
    (L - k + 1) - m * k of them. When that bound is non-positive the filter admits
    everything and is switched off, which is correct rather than merely safe: at low
    identity the representative list is short and the scan is already cheap. This is the
    same pigeonhole argument CD-HIT uses for its short-word filter.
    """
    if threshold >= 1.0:
        return 0, 0
    m = int(L * (1.0 - threshold))
    # Largest k that still leaves a positive bound. A bigger k is a more selective
    # index, but tolerates fewer mismatches before the bound collapses, so at low
    # identity we step down rather than switching the filter off.
    for kk in range(k, 1, -1):
        if L < kk:
            continue
        min_shared = (L - kk + 1) - m * kk
        if min_shared > 0:
            return kk, min_shared
    return 0, 0


def cluster(seqs: Sequence[str], threshold: float) -> Dict[str, int]:
    """Greedy incremental clustering, the CD-HIT algorithm, with a k-mer prefilter.

    The greedy walk is unchanged and the result is identical to the unfiltered version:
    the prefilter only skips representatives that provably cannot meet the threshold.
    Without it the walk is quadratic in the number of clusters and does not finish on a
    full library.
    """
    import numpy as np

    uniq = sorted(set(seqs), key=lambda s: (-len(s), s))
    if threshold >= 1.0:
        return {s: i for i, s in enumerate(uniq)}

    out: Dict[str, int] = {}
    n_clusters = 0
    buf: Dict[int, np.ndarray] = {}
    caps: Dict[int, int] = {}
    n_used: Dict[int, int] = {}
    ids: Dict[int, List[int]] = collections.defaultdict(list)
    # (length, kmer) -> list of row indices into buf[length]
    index: Dict[Tuple[int, str], List[int]] = collections.defaultdict(list)

    for s in uniq:
        L = len(s)
        k, min_shared = _kmer_params(threshold, L)
        vec = np.frombuffer(s.encode(), dtype=np.uint8)
        used = n_used.get(L, 0)
        found = None

        if used:
            if k:
                tally: collections.Counter = collections.Counter()
                for i in range(L - k + 1):
                    for row in index.get((L, s[i:i + k]), ()):
                        tally[row] += 1
                cand = sorted(r for r, c in tally.items() if c >= min_shared)
            else:
                cand = range(used)
            for row in cand:
                if (buf[L][row] == vec).sum() >= threshold * L:
                    found = ids[L][row]
                    break

        if found is None:
            found = n_clusters
            n_clusters += 1
            cap = caps.get(L, 0)
            if L not in buf:
                buf[L] = np.empty((64, L), dtype=np.uint8)
                caps[L], used = 64, 0
            elif used == cap:
                grown = np.empty((cap * 2, L), dtype=np.uint8)
                grown[:cap] = buf[L]
                buf[L], caps[L] = grown, cap * 2
            buf[L][used] = vec
            n_used[L] = used + 1
            ids[L].append(found)
            if k:
                for i in range(L - k + 1):
                    index[(L, s[i:i + k])].append(used)
        out[s] = found
    return out


def read_modules(path: str) -> List[dict]:
    # The full library is kept gzipped; it is 790MB expanded, which is a fifth of the
    # free space on the machine this runs on.
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", newline="") as fh:
        return [r for r in csv.DictReader(fh, delimiter="\t")
                if r["slot_type"] not in EXCLUDED]


def representatives(assign: Dict[str, int]) -> Dict[int, Tuple]:
    """One representative per cluster, grouped by length, as a matrix plus its cluster ids.

    Shared by OOV measurement and by emission so that both decide membership the same way.
    """
    import numpy as np

    by_len: Dict[int, List[Tuple]] = collections.defaultdict(list)
    seen = set()
    for seq, c in assign.items():
        if c not in seen:
            seen.add(c)
            by_len[len(seq)].append((np.frombuffer(seq.encode(), dtype=np.uint8), c))
    return {L: (np.vstack([v for v, _ in rows]), [c for _, c in rows])
            for L, rows in by_len.items() if rows}


def match_cluster(reps, seq: str, threshold: float) -> Optional[int]:
    """Cluster id of the closest representative within threshold, else None.

    The emitter previously required an exact string match, so a held-out sequence inside an
    existing cluster still became OOV. That made the OOV rate written to disk a different
    quantity from the OOV(tau) the frozen selection rule is stated over, which is measured
    here against cluster representatives.
    """
    import numpy as np

    entry = reps.get(len(seq))
    if entry is None:
        return None
    mat, ids = entry
    shared = (mat == np.frombuffer(seq.encode(), dtype=np.uint8)).sum(axis=1)
    best = int(shared.argmax())
    return ids[best] if shared[best] >= threshold * len(seq) else None


def evaluate(train: List[str], val: List[str], threshold: float) -> dict:
    """Measure m(tau) and OOV(tau) for one slot type at one threshold."""
    assign = cluster(train, threshold)
    counts = collections.Counter(assign[s] for s in train)
    med = statistics.median(counts.values()) if counts else 0.0
    # coverage: share of TRAINING TOKEN MASS in types holding at least COVERAGE_CUT tokens
    total = sum(counts.values())
    coverage = (sum(c for c in counts.values() if c >= COVERAGE_CUT) / total) if total else 0.0
    if val:
        # Vectorised, and deduplicated first. A validation sequence is out of vocabulary
        # when it matches no cluster representative at this threshold. Done naively this
        # is len(val) * n_clusters scalar comparisons in Python, which on a real library
        # is the single slowest thing in the pipeline and does not finish.
        reps = representatives(assign)
        counts_val = collections.Counter(val)
        unseen = 0
        for seq, mult in counts_val.items():
            if seq in assign:
                continue
            if match_cluster(reps, seq, threshold) is None:
                unseen += mult
        oov = unseen / len(val)
    else:
        oov = float("nan")
    return {"threshold": threshold, "n_types": len(set(assign.values())),
            "median_tokens_per_type": float(med), "coverage": round(coverage, 5),
            "oov": round(oov, 5),
            "train_tokens": len(train), "val_tokens": len(val)}


def _admissible(rows: List[dict]) -> List[dict]:
    """Rows satisfying all three frozen constraints."""
    return [r for r in rows
            if r["oov"] == r["oov"] and r["oov"] <= OOV_MAX
            and r["coverage"] >= COVERAGE_MIN and r["n_types"] >= MIN_TYPES]


def select_argmax_median(rows: List[dict]) -> Tuple[Optional[dict], str]:
    """THE FROZEN CRITERION (2026-12-26).

    Maximise the median tokens per type subject to OOV <= 0.05, coverage >= 0.95 and
    at least 100 types. Ties break toward the finer threshold.

    The registered rule's median >= 50 was doing two jobs: checking that types are
    sufficiently attested, and braking the "select the finest tau" direction. Coverage
    does the first and cannot do the second, because token mass concentrates in public
    clones and stays high at every granularity, which is why finest-admissible ran to
    tau = 1.00. Keeping the median as the quantity MAXIMISED, rather than as a bar it can
    never clear on this data, restores the brake using a statistic that was already
    registered. No new constant is introduced: 50 survives as the attestation level
    inside coverage, 0.05 as the tolerance, and 0.95 is 1 - 0.05 from proposal.tex.
    """
    ok = _admissible(rows)
    if not ok:
        return None, ("no threshold satisfies OOV <= %.2f, coverage >= %.2f and >= %d types"
                      % (OOV_MAX, COVERAGE_MIN, MIN_TYPES))
    return max(ok, key=lambda r: (r["median_tokens_per_type"], r["threshold"])), "ok"


def select_coarsest(rows: List[dict]) -> Tuple[Optional[dict], str]:
    """Sensitivity arm: coarsest admissible threshold."""
    ok = _admissible(rows)
    return (min(ok, key=lambda r: r["threshold"]), "ok") if ok else (None, "none admissible")


def select_amended(rows: List[dict]) -> Tuple[Optional[dict], str]:
    """The amended criterion. Secondary; the registered rule in select() stays primary."""
    ok = _admissible(rows)
    if not ok:
        return None, ("no threshold satisfies OOV <= %.2f, coverage >= %.2f and "
                      ">= %d types" % (OOV_MAX, COVERAGE_MIN, MIN_TYPES))
    return max(ok, key=lambda r: r["threshold"]), "ok"


def select(rows: List[dict], force: Optional[float] = None) -> Tuple[Optional[dict], str]:
    if force is not None:
        hit = [r for r in rows if abs(r["threshold"] - force) < 1e-9]
        if not hit:
            return None, "forced threshold %.2f is not in the candidate set" % force
        return hit[0], ("FORCED to %.2f, the proposal's rule was NOT applied; this "
                        "vocabulary is provisional and must not be used for a reported "
                        "endpoint" % force)
    ok = [r for r in rows
          if r["oov"] == r["oov"] and r["oov"] <= OOV_MAX
          and r["median_tokens_per_type"] >= MEDIAN_MIN]
    if not ok:
        return None, "no threshold satisfies OOV <= %.2f and median >= %d" % (OOV_MAX, MEDIAN_MIN)
    best = max(ok, key=lambda r: r["threshold"])
    if best["n_types"] < MIN_TYPES:
        return best, "selected threshold yields %d types, below the floor of %d" % (
            best["n_types"], MIN_TYPES)
    return best, "ok"


def main(a) -> int:
    mods = read_modules(a.modules)
    hold = set(a.holdout_animal)
    val = set(a.validation_animal)
    report: Dict[str, dict] = {}
    per_rule: Dict[str, Dict[str, tuple]] = {}
    token_of: Dict[Tuple[str, str], int] = {}
    matcher: Dict[str, tuple] = {}
    vocab_rows: List[dict] = []
    next_id = 0

    for slot in sorted({m["slot_type"] for m in mods}):
        rows = [m for m in mods if m["slot_type"] == slot]
        tr = [m["aa_seq"] for m in rows
              if m["animal_bc"] not in hold and m["animal_bc"] not in val]
        va = [m["aa_seq"] for m in rows if m["animal_bc"] in val]
        if not tr:
            report[slot] = {"status": "no training tokens"}
            continue
        sweep = [evaluate(tr, va, t) for t in THRESHOLDS]
        chosen, status = select(sweep, a.force_threshold)
        amended, amended_status = select_amended(sweep)          # finest admissible
        argmax, argmax_status = select_argmax_median(sweep)      # FROZEN
        coarsest, coarsest_status = select_coarsest(sweep)
        # Tokens are emitted from whichever criterion is in force. Every verdict is
        # always reported; only this decides which one builds the vocabulary.
        picks = {"registered": chosen, "argmax-median": argmax,
                 "coarsest": coarsest, "finest": amended}
        report[slot] = {"sweep": sweep,
                        "registered_primary": {"selected": chosen, "status": status},
                        "frozen_argmax_median": {"selected": argmax, "status": argmax_status},
                        "sensitivity_finest": {"selected": amended, "status": amended_status},
                        "sensitivity_coarsest": {"selected": coarsest, "status": coarsest_status},
                        "selected": picks["argmax-median" if a.rule == "all" else a.rule],
                        "variable_length": len({len(s) for s in tr}) > 1}
        if a.rule == "all":
            # one clustering per DISTINCT threshold, shared across rules that agree
            for rname in ("argmax-median", "coarsest", "finest"):
                sel = picks[rname]
                if sel is None:
                    continue
                per_rule.setdefault(rname, {})[slot] = (
                    cluster(tr, sel["threshold"]), sel["threshold"])
            continue
        in_force = picks[a.rule]
        if in_force is None:
            continue
        assign = cluster(tr, in_force["threshold"])
        counts = collections.Counter(assign.values())
        local_to_global: Dict[int, int] = {}
        first_seq: Dict[int, str] = {}
        for s in sorted(assign, key=lambda x: (-counts[assign[x]], x)):
            c = assign[s]
            if c not in local_to_global:
                local_to_global[c] = next_id
                first_seq[c] = s
                vocab_rows.append({"token_id": next_id, "slot_type": slot,
                                   "representative_aa": s, "n_train_tokens": counts[c]})
                next_id += 1
            token_of[(slot, s)] = local_to_global[c]
        matcher[slot] = (representatives(assign), in_force["threshold"], local_to_global)

    if a.rule == "all":
        base_t, base_v = a.tokens_out, a.vocab_out
        for rname, slots in per_rule.items():
            tag = rname.replace("-", "_")
            tok = {}
            vrows: List[dict] = []
            nid = 0
            for slot, (assign, _tau) in slots.items():
                counts = collections.Counter(assign.values())
                local: Dict[int, int] = {}
                for seq in sorted(assign, key=lambda x: (-counts[assign[x]], x)):
                    c = assign[seq]
                    if c not in local:
                        local[c] = nid
                        vrows.append({"token_id": nid, "slot_type": slot,
                                      "representative_aa": seq,
                                      "n_train_tokens": counts[c]})
                        nid += 1
                    tok[(slot, seq)] = local[c]
            oid = nid
            tp = base_t.replace(".tsv", f".{tag}.tsv")
            vp = base_v.replace(".tsv", f".{tag}.tsv")
            with open(tp, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=TOKENS_HEADER, delimiter="\t",
                                   lineterminator="\n", extrasaction="ignore")
                w.writeheader()
                for m in mods:
                    w.writerow({**m, "token_id": tok.get((m["slot_type"], m["aa_seq"]), oid)})
            vrows.append({"token_id": oid, "slot_type": "OOV",
                          "representative_aa": "", "n_train_tokens": 0})
            with open(vp, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=VOCAB_HEADER, delimiter="\t",
                                   lineterminator="\n")
                w.writeheader(); w.writerows(vrows)
            print(f"wrote {tp} ({len(vrows)} types)", file=sys.stderr)
        out = {"modules_in": len(mods), "tokens_built_from": "all",
               "per_slot": report}
        json.dump(out, sys.stdout, indent=1); sys.stdout.write("\n")
        if a.stats:
            json.dump(out, open(a.stats, "w"), indent=1)
        return 0

    oov_id = next_id
    with open(a.tokens_out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=TOKENS_HEADER, delimiter="\t",
                           lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        n_oov = 0
        n_matched = 0
        for m in mods:
            key = (m["slot_type"], m["aa_seq"])
            tid = token_of.get(key)
            if tid is None:
                # Not an exact hit. OOV(tau), the quantity the frozen rule is stated over,
                # counts a sequence as in vocabulary when it matches a cluster
                # representative at tau, so emission must use that test too or the OOV
                # rate on disk is a different quantity from the one selected against.
                entry = matcher.get(m["slot_type"])
                c = match_cluster(entry[0], m["aa_seq"], entry[1]) if entry else None
                if c is None:
                    tid = oov_id
                    n_oov += 1
                else:
                    tid = entry[2][c]
                    n_matched += 1
            w.writerow({**m, "token_id": tid})
    vocab_rows.append({"token_id": oov_id, "slot_type": "OOV",
                       "representative_aa": "", "n_train_tokens": 0})
    with open(a.vocab_out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=VOCAB_HEADER, delimiter="\t",
                           lineterminator="\n")
        w.writeheader()
        w.writerows(vocab_rows)

    out = {"modules_in": len(mods), "vocabulary_size": len(vocab_rows),
           "oov_tokens_emitted": n_oov,
           "oov_rate_emitted": round(n_oov / len(mods), 6) if mods else None,
           "assigned_by_threshold_match": n_matched,
           "holdout_animal": sorted(hold), "validation_animal": sorted(val),
           "tokens_built_from": a.rule,
           "rule_registered": {"oov_max": OOV_MAX, "median_min": MEDIAN_MIN,
                               "min_types": MIN_TYPES, "thresholds": list(THRESHOLDS)},
           "rule_amended": {"oov_max": OOV_MAX, "coverage_min": COVERAGE_MIN,
                            "coverage_cut": COVERAGE_CUT, "min_types": MIN_TYPES,
                            "frozen": "2026-12-26",
                            "coverage_min_source": "1 - OOV_MAX, proposal.tex; NOT "
                                                   "derived from any measured value"},
           "per_slot": report}
    json.dump(out, sys.stdout, indent=1)
    sys.stdout.write("\n")
    if a.stats:
        json.dump(out, open(a.stats, "w"), indent=1)
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modules", required=True)
    p.add_argument("--tokens-out", required=True)
    p.add_argument("--vocab-out", required=True)
    p.add_argument("--holdout-animal", nargs="+", required=True,
                   help="test animal for this fold; never influences the vocabulary")
    p.add_argument("--validation-animal", nargs="+", required=True,
                   help="reserved animal standing in for a held-out animal when OOV is measured")
    p.add_argument("--stats")
    p.add_argument("--rule", default="registered",
                   choices=("registered", "argmax-median", "coarsest", "finest", "all"),
                   help="which criterion emits tokens. All four verdicts are reported "
                        "regardless; this only decides which builds the vocabulary. "
                        "argmax-median is the criterion frozen on 2026-12-26.")
    p.add_argument("--force-threshold", type=float,
                   help="bypass the selection rule and use this threshold. For "
                        "provisional runs only; the output records that the rule was "
                        "not applied.")
    raise SystemExit(main(p.parse_args()))
