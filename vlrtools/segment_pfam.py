"""Read PF00560 domain hits and infer ordered repeat boundaries from their spacing."""

from collections import Counter
from dataclasses import dataclass

GAP_TO_SLOT = {31: "LRR-NT", 18: "LRR1", 24: "LRRv", 11: "CP"}
SLOT_RANK = {"LRR-NT": 0, "LRR1": 1, "LRRv": 2, "CP": 3}
UNASSIGNED = "UNASSIGNED"


@dataclass
class Hit:
    ali_from: int
    ali_to: int
    score: float
    slot_type: str = UNASSIGNED


def verify_hmm(path):
    fields = {}
    with open(path) as stream:
        for line in stream:
            parts = line.split()
            if parts and parts[0] in {"NAME", "ACC", "LENG"}:
                key = parts[0]
                if key in fields or len(parts) < 2:
                    raise ValueError(f"Invalid or repeated {key} in {path}")
                fields[key] = parts[1]
    if (
        fields.get("NAME") != "LRR_1"
        or fields.get("ACC") != "PF00560.41"
        or not fields.get("LENG", "").isdigit()
    ):
        raise ValueError(f"Expected a single PF00560.41 profile in {path}")
    return {"name": fields["NAME"], "acc": fields["ACC"], "leng": fields["LENG"]}


def write_fasta(sequences, path):
    names = {}
    with open(path, "w") as handle:
        for i, sequence in enumerate(sequences):
            names[f"m{i}"] = i
            handle.write(f">m{i}\n{sequence}\n")
    return names


def parse_domtblout(path, names):
    by_index = {}
    with open(path) as stream:
        for number, line in enumerate(stream, 1):
            if line.startswith("#") or not line.strip():
                continue
            fields = line.split()
            if len(fields) < 22 or fields[0] not in names:
                raise ValueError(f"Invalid domain hit in {path} at line {number}")
            # HMMER alignment endpoints are one-based and inclusive.
            hit = Hit(int(fields[17]), int(fields[18]), float(fields[13]))
            by_index.setdefault(names[fields[0]], []).append(hit)
    return by_index


def dedupe_hits(hits):
    """Keep the highest score when alignments overlap by half the shorter span."""
    kept = []
    for hit in sorted(hits, key=lambda h: (-h.score, h.ali_from)):
        for other in kept:
            overlap = (
                min(hit.ali_to, other.ali_to) - max(hit.ali_from, other.ali_from) + 1
            )
            shorter = min(hit.ali_to - hit.ali_from, other.ali_to - other.ali_from) + 1
            if 2 * overlap >= shorter:
                break
        else:
            kept.append(hit)
    return sorted(kept, key=lambda h: h.ali_from)


def classify_by_gap(gap, tol):
    matches = [slot for length, slot in GAP_TO_SLOT.items() if abs(gap - length) <= tol]
    return matches[0] if len(matches) == 1 else None


def assign_slots(hits, tol):
    """Assign only unambiguous gaps in receptor order. The last hit has no gap."""
    rank = -1
    for hit in hits:
        hit.slot_type = UNASSIGNED
    for hit, following in zip(hits, hits[1:]):
        slot = classify_by_gap(following.ali_from - hit.ali_from, tol)
        if slot is not None and SLOT_RANK[slot] >= rank:
            hit.slot_type = slot
            rank = SLOT_RANK[slot]
    counts = Counter(hit.slot_type for hit in hits)
    for hit in hits:
        if hit.slot_type != "LRRv" and counts[hit.slot_type] > 1:
            hit.slot_type = UNASSIGNED
