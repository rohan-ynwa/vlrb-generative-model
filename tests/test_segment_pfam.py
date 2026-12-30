import pytest

from vlrtools import segment_pfam as pf


def test_refuse_other_accession(tmp_path):
    path = tmp_path / "test.hmm"
    path.write_text("NAME  LRR_1\nACC   PF005600.41\nLENG  23\n")
    with pytest.raises(ValueError):
        pf.verify_hmm(path)


def test_reject_malformed_hit(tmp_path):
    path = tmp_path / "test.dom"
    path.write_text("m0 truncated\n")
    with pytest.raises(ValueError):
        pf.parse_domtblout(path, {"m0": 0})


def test_domain_alignment_coordinates(tmp_path):
    fasta = tmp_path / "input.fa"
    ids = pf.write_fasta(["ABC", "DEF"], fasta)
    assert fasta.read_text() == ">m0\nABC\n>m1\nDEF\n"
    table = tmp_path / "hits.tbl"
    table.write_text(
        "# header\nm1 - 3 LRR_1 PF00560.41 23 0 10 0 1 1 0 0 8.5 0 1 3 1 3 1 3 1\n"
    )
    assert pf.parse_domtblout(table, ids) == {1: [pf.Hit(1, 3, 8.5)]}


@pytest.mark.parametrize(
    "gap, expected",
    [
        (22, "LRRv"),
        (26, "LRRv"),
        (21, None),
        (27, None),
        (31, "LRR-NT"),
        (18, "LRR1"),
        (11, "CP"),
    ],
)
def test_gap_tolerance(gap, expected):
    assert pf.classify_by_gap(gap, 2) == expected


def test_deduplication_uses_inclusive_overlap_and_score():
    hits = [pf.Hit(11, 30, 3), pf.Hit(1, 20, 4), pf.Hit(12, 31, 2)]
    assert pf.dedupe_hits(hits) == [hits[1], hits[2]]


@pytest.mark.parametrize(
    "starts, expected",
    [
        (
            [1, 32, 50, 74, 98, 109],
            ["LRR-NT", "LRR1", "LRRv", "LRRv", "CP", "UNASSIGNED"],
        ),
        ([1, 19, 37, 61], ["UNASSIGNED", "UNASSIGNED", "LRRv", "UNASSIGNED"]),
        ([1, 25, 43, 67], ["LRRv", "UNASSIGNED", "LRRv", "UNASSIGNED"]),
    ],
)
def test_ordered_nonterminal_slots(starts, expected):
    hits = [pf.Hit(i, i + 10, 9) for i in starts]
    pf.assign_slots(hits, 2)
    assert [h.slot_type for h in hits] == expected
