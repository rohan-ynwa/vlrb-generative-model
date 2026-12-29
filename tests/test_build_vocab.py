"""Emission must decide vocabulary membership the way the selection rule does."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from vlrtools import build_vocab


def test_match_cluster_finds_a_near_sequence_the_exact_lookup_would_miss():
    assign = build_vocab.cluster(["AAAAAAAAAA", "CCCCCCCCCC"], 0.75)
    reps = build_vocab.representatives(assign)
    # one substitution in ten is 0.9 identity, inside a 0.75 threshold
    assert build_vocab.match_cluster(reps, "AAAAAAAAAG", 0.75) == assign["AAAAAAAAAA"]


def test_match_cluster_rejects_a_sequence_outside_the_threshold():
    assign = build_vocab.cluster(["AAAAAAAAAA"], 0.75)
    reps = build_vocab.representatives(assign)
    assert build_vocab.match_cluster(reps, "GGGGGGGGGG", 0.75) is None


def test_match_cluster_rejects_a_different_length():
    assign = build_vocab.cluster(["AAAAAAAAAA"], 0.75)
    reps = build_vocab.representatives(assign)
    assert build_vocab.match_cluster(reps, "AAAAAAAAA", 0.75) is None


def test_representatives_keeps_one_sequence_per_cluster():
    assign = build_vocab.cluster(["AAAAAAAAAA", "AAAAAAAAAG", "CCCCCCCCCC"], 0.75)
    reps = build_vocab.representatives(assign)
    rows = sum(mat.shape[0] for mat, _ in reps.values())
    assert rows == len(set(assign.values()))
