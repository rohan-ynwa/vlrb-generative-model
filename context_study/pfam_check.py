"""PF00560 sensitivity on the exact held-out rows that supplied the original predictions."""

import collections
import gzip
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from vlrtools import call_receptors as cr
from vlrtools import segment_motif as motif
from vlrtools import segment_pfam as pf

from .data import FOLDS, digest, load, save_json
from .report import PROTOCOL, read_seed

OUT = Path("out")
STUDY = Path("original")


def row_ids(fold):
    # Mirror sorting in load_corpus and unpack. Verify all target labels separately.
    groups = collections.defaultdict(list)
    with open(f"work/vocab6/corpus.{fold}.tsv") as stream:
        next(stream)
        for line in stream:
            rid, bc, pos, slot, token = line.rstrip().split("\t")
            if slot in ("SP", "stalk"):
                continue
            groups[rid].append((int(pos), slot, int(token), bc))
    data, train, meta = load(fold)
    nested = collections.defaultdict(list)
    for rid, tokens in groups.items():
        seq = sorted(tokens)
        nested[tuple(t[1] for t in seq)].append((rid, seq))
    keys = data.keys(~train, train)
    wanted = {}
    i = 0
    for layout, rows in sorted(nested.items()):
        for rid, seq in rows:
            if seq[0][3] == fold:
                assert not train[i]
                k = layout.count("LRRv")
                assert int(data.k[i]) == k
                assert [t[2] for t in seq if t[1] == "LRRv"] == data.x[
                    i, 2 : 2 + k
                ].tolist()
                if k >= 3:
                    wanted[rid] = (fold, i, k)
            i += 1
    assert i == len(train)
    config = json.loads(PROTOCOL.read_text())
    for seed in config["seeds"]:
        read_seed(STUDY / f"study-{fold}-{seed}", keys, meta, seed, config)
    return wanted


def recover(wanted):
    found = {}
    with gzip.open("reads.fastq.gz", "rb") as fh:
        for header in fh:
            ids = header.split()[:2]
            read = fh.readline()
            fh.readline()
            fh.readline()
            rid = ids[1].decode() if len(ids) > 1 else ids[0][1:].decode()
            if rid not in wanted:
                continue
            fold, _, k = wanted[rid]
            seq, pos, _ = cr.orient(read.strip().decode().upper(), 0)
            assert cr.demux(seq, pos, 0) == fold
            _, nt = cr.extract_umi_and_orf_span(seq, pos, cr.UMI_LEN, 0)
            _, distance, protein, start = cr.call_frame(
                nt, cr.STALK_MOTIF, cr.STALK_MAX_DIFF
            )
            assert distance < cr.STALK_MAX_DIFF and start >= 0
            aa = protein[: start + len(cr.STALK_MOTIF)]
            modules, _ = motif.segment(aa)
            starts = [m["start"] for m in modules if m["slot_type"] == "LRRv"]
            assert len(starts) == k, (fold, k, len(starts))
            found[rid] = (aa, starts)
    if len(found) != len(wanted):
        raise ValueError(f"Only {len(found)} of {len(wanted)} recovered")
    return found


def annotate(wanted, found):
    # Fixed Gate 2 phase (+4 with Pfam 1-based and motif 0-based).
    # Match the search database size to the 3334-molecule original gate.
    pf.verify_hmm("PF00560.hmm")
    names = sorted(found)
    np.random.default_rng(128).shuffle(names)
    flags = collections.defaultdict(dict)
    offsets = collections.Counter()
    for start in range(0, len(names), 3334):
        block = names[start : start + 3334]
        with tempfile.TemporaryDirectory() as tmp:
            fa, dom = Path(tmp) / "input.fa", Path(tmp) / "result.tbl"
            ids = pf.write_fasta((found[r][0] for r in block), fa)
            subprocess.run(
                [
                    "hmmsearch",
                    "--cpu",
                    "6",
                    "-Z",
                    "3334",
                    "-E",
                    "1",
                    "--domE",
                    "1",
                    "--noali",
                    "--domtblout",
                    str(dom),
                    "PF00560.hmm",
                    str(fa),
                ],
                stdout=subprocess.DEVNULL,
                check=True,
            )
            calls = pf.parse_domtblout(dom, ids)
        for i, rid in enumerate(block):
            f, row, _ = wanted[rid]
            hits = pf.dedupe_hits(calls.get(i, []))
            pf.assign_slots(hits, 2)
            obs = [h.ali_from for h in hits if h.slot_type == "LRRv"]
            orig = found[rid][1][:-1]
            for a in obs:
                offsets[a - min(orig, key=lambda t: abs(a - t))] += 1
            diff = [abs(a - 4 - b) for a, b in zip(obs, orig)]
            count = len(obs) == len(orig)
            flags[f][row] = (
                len(hits) > 0,
                count,
                count and max(diff, default=999) <= 1,
                count and max(diff, default=999) == 0,
                [any(abs(a - 4 - b) <= 1 for a in obs) for b in orig],
            )
        print("Pfam", start + len(block), len(names), flush=True)
    return flags, offsets


def summarize(flags, offsets):
    out = {
        "profile": pf.verify_hmm("PF00560.hmm"),
        "sha": digest("PF00560.hmm"),
        "phase_histogram": offsets.most_common(10),
        "groups": {},
        "rows": {},
    }
    for f in FOLDS:
        paths = [STUDY / f"study-{f}-{s}" for s in range(3)]
        with np.load(paths[0] / "targets.npz") as keys:
            core = (keys["j"] >= 3) & ~keys["public"]
            ids = keys["row"][core]
            j, k = keys["j"][core], keys["k"][core]
        status = [flags[f][int(i)] for i in ids]
        hit, count, near, exact = [np.array([v[t] for v in status]) for t in range(4)]
        internal = j < k
        triple = np.array(
            [a < b and all(v[4][a - 3 : a]) for v, a, b in zip(status, j, k)]
        )
        arms = {
            a: np.stack([np.load(p / (a + ".npy"))[core] for p in paths])
            for a in ("T0", "T1", "Tfull")
        }
        out["rows"][f] = len(flags[f])
        for name, mask in {
            "all_private": np.ones(len(j), bool),
            "any_hit": hit,
            "count": count,
            "all_within_one": near,
            "all_exact": exact,
            "other": ~near,
            "internal": internal,
            "internal_triple": triple,
        }.items():
            if not mask.any():
                continue
            row = out["groups"].setdefault(name, {"folds": {}})
            row["folds"][f] = {
                "n": int(mask.sum()),
                "rows": len(np.unique(ids[mask])),
                "adjacent": (arms["T0"] - arms["T1"])[:, mask].mean(1).tolist(),
                "history": (arms["T1"] - arms["Tfull"])[:, mask].mean(1).tolist(),
            }
    for group in out["groups"].values():
        data = list(group["folds"].values())
        group["targets"] = sum(v["n"] for v in data)
        group["rows"] = sum(v["rows"] for v in data)
        for a in ("adjacent", "history"):
            gains = np.mean([v[a] for v in data], axis=1)
            group[a] = {
                "mean": float(gains.mean()),
                "positive": int((gains > 0).sum()),
                "animals": len(gains),
            }
    if out["groups"]["all_private"]["targets"] != 81588:
        raise ValueError("Unexpected private target count")
    save_json(OUT / "pfam.json", out)
