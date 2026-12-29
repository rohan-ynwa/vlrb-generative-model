"""Tests for the primary motif annotator.

Every synthetic molecule here is built from the four motifs in CONTRACT.md and the six
published length filters. No consensus sequence is hand-written.
"""
import os, subprocess, sys, csv, json, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from vlrtools import segment_motif as sm
from vlrtools.call_receptors import STALK_MOTIF, LRR1_MOTIF


def fill(motif, filler="A"):
    """Realise a motif: wildcards become `filler`, conserved positions stay."""
    return "".join(filler if c == "x" else c for c in motif)


def make_molecule(n_lrrv=2, loop_len=10, truncated=False, break_loop=False):
    sp_nt = "" if truncated else "M" * (sm.LEN_SP + sm.LEN_LRR_NT)
    lrr1 = fill(LRR1_MOTIF)
    assert len(lrr1) == sm.LEN_LRR1
    lrrv_unit = fill(sm.LRRV_MOTIF) + "G" * (sm.LEN_LRRV - len(sm.LRRV_MOTIF))
    assert len(lrrv_unit) == sm.LEN_LRRV
    cp = "P" * sm.LEN_CP
    # LRR-CT carrying Wxxx-loop-xxC, or a broken version with no W/C pair
    ct = ("K" * 3 + "W" + "Q" * (sm.LOOP_W_OFFSET - 1) + "L" * loop_len
          + "Q" * sm.LOOP_C_OFFSET + "C" + "K" * 3)
    if break_loop:
        ct = ct.replace("W", "K").replace("C", "K")
    return sp_nt + lrr1 + lrrv_unit * n_lrrv + cp + ct + STALK_MOTIF


def test_full_molecule_annotates_every_slot():
    mods, reason = sm.segment(make_molecule(n_lrrv=2))
    assert reason == "ok"
    types = [m["slot_type"] for m in mods]
    assert types == ["SP", "LRR-NT", "LRR1", "LRRv", "LRRv", "CP", "LRR-CT", "loop", "stalk"]


def test_slot_indices_are_contiguous_and_ordered():
    mods, _ = sm.segment(make_molecule())
    assert [m["slot_index"] for m in mods] == list(range(len(mods)))
    assert all(a["start"] <= b["start"] for a, b in zip(mods, mods[1:]))


def test_published_lengths_are_respected():
    mods, _ = sm.segment(make_molecule())
    want = {"SP": sm.LEN_SP, "LRR-NT": sm.LEN_LRR_NT, "LRR1": sm.LEN_LRR1,
            "LRRv": sm.LEN_LRRV, "CP": sm.LEN_CP}
    for m in mods:
        if m["slot_type"] in want:
            assert m["end"] - m["start"] == want[m["slot_type"]], m


def test_lrrv_count_recovered_exactly():
    for n in (1, 2, 3, 5):
        mods, _ = sm.segment(make_molecule(n_lrrv=n))
        assert sum(1 for m in mods if m["slot_type"] == "LRRv") == n


def test_missing_loop_is_rejected_this_is_the_stage1_gap():
    """Stage 1 cannot test LRR-CT. This annotator must, or the overcount propagates."""
    mods, reason = sm.segment(make_molecule(break_loop=True))
    assert mods == [] and reason == "no_loop"


def test_missing_stalk_rejected():
    m = make_molecule()
    assert sm.segment(m[: -len(STALK_MOTIF)] + "Z" * len(STALK_MOTIF))[1] == "no_stalk"


def test_no_lrr1_rejected():
    mods, reason = sm.segment("Q" * 60 + "P" * sm.LEN_CP + STALK_MOTIF)
    assert mods == [] and reason in ("no_lrr1", "no_lrrv")


def test_truncated_nterminus_annotates_without_sp_and_nt():
    mods, reason = sm.segment(make_molecule(truncated=True))
    assert reason == "truncated"
    assert {m["slot_type"] for m in mods}.isdisjoint({"SP", "LRR-NT"})
    assert any(m["slot_type"] == "LRR1" for m in mods)


def test_loop_follows_the_published_schema():
    mol = make_molecule(loop_len=12)
    mods, _ = sm.segment(mol)
    loop = next(m for m in mods if m["slot_type"] == "loop")
    assert mol[loop["start"] - sm.LOOP_W_OFFSET] == "W"
    assert mol[loop["end"] + sm.LOOP_C_OFFSET] == "C"


def test_methods_distinguish_published_from_fallback():
    mods, _ = sm.segment(make_molecule())
    by = {m["slot_type"]: m["method"] for m in mods}
    assert by["LRR1"] == "motif" and by["LRRv"] == "motif" and by["stalk"] == "motif"
    assert by["LRR-NT"].startswith("fallback") and by["CP"].startswith("fallback")


def test_modules_abut_with_no_gap_between_lrr1_and_lrrv():
    mods, _ = sm.segment(make_molecule(n_lrrv=3))
    chain = [m for m in mods if m["slot_type"] in ("LRR1", "LRRv", "CP")]
    for a, b in zip(chain, chain[1:]):
        assert a["end"] == b["start"], (a, b)


def test_cli_roundtrip_emits_contract_schema():
    mol = make_molecule()
    with tempfile.TemporaryDirectory() as d:
        mpath, opath = os.path.join(d, "m.tsv"), os.path.join(d, "mod.tsv")
        with open(mpath, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["read_id", "animal_bc", "frame", "nt_len",
                                               "aa_len", "aa_seq"], delimiter="\t",
                               lineterminator="\n")
            w.writeheader()
            w.writerow({"read_id": "r1", "animal_bc": "ATAAAT", "frame": 0,
                        "nt_len": len(mol) * 3, "aa_len": len(mol), "aa_seq": mol})
        pkg_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
        r = subprocess.run([sys.executable, "-m", "vlrtools.segment_motif",
                            "--in", mpath, "--out", opath],
                           capture_output=True, text=True, cwd=pkg_root)
        assert r.returncode == 0, r.stderr
        with open(opath, newline="") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
        assert rows and set(sm.OUTPUT_HEADER).issubset(rows[0].keys())
        assert all(row["animal_bc"] == "ATAAAT" for row in rows)
        assert json.loads(r.stdout)["molecules_annotated"] == 1


def test_stats_report_lrrv_distribution():
    mols = [make_molecule(n_lrrv=n) for n in (1, 2, 2, 3)]
    with tempfile.TemporaryDirectory() as d:
        mpath, opath = os.path.join(d, "m.tsv"), os.path.join(d, "mod.tsv")
        with open(mpath, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["read_id", "animal_bc", "frame", "nt_len",
                                               "aa_len", "aa_seq"], delimiter="\t",
                               lineterminator="\n")
            w.writeheader()
            for i, m in enumerate(mols):
                w.writerow({"read_id": f"r{i}", "animal_bc": "ATAAAT", "frame": 0,
                            "nt_len": len(m) * 3, "aa_len": len(m), "aa_seq": m})
        stats = sm.run(mpath, opath)
    assert stats["lrrv_per_molecule_mean"] == 2.0
    assert stats["lrrv_per_molecule_hist"] == {1: 1, 2: 2, 3: 1}
