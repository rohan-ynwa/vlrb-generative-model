#!/usr/bin/env python3
"""Tests for Stage 1 (src/call_receptors.py).

Every read used here is synthesised from the oligo structure in ../CONTRACT.md, so
the suite is hermetic: it never reads the SRA FASTQ. Where a test asserts a count
measured on real data, the number is named as such and the command that produced it
is given in the docstring, not implied.

Run:  python3 -I -m unittest discover -s pipeline/tests -t pipeline
  or: python3 -I pipeline/tests/test_call_receptors.py
"""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "src")
)

from vlrtools import call_receptors as cr  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic read construction
# ---------------------------------------------------------------------------

# One codon per amino acid, taken from the module's own codon table so the test
# cannot drift from the translator it is testing.
_BACK = {}
for _codon, _aa in sorted(cr.CODON_TABLE.items()):
    _BACK.setdefault(_aa, _codon)


def back_translate(protein: str) -> str:
    return "".join(_BACK[aa] for aa in protein)


# The last 7 residues of the stalk motif (CALCRKR) plus the stop are encoded by the
# RT oligo's annealing arm, not by the insert between the primers. The two bases
# below complete the codon that straddles the junction. Verified by the assertion
# in test_stalk_tail_is_encoded_by_the_rt_arm.
STALK_HEAD = cr.STALK_MOTIF[:-7]
JUNCTION_BASES = "TG"

NTERM_FILLER = "A" * 45            # no L, N or F, so it cannot match the LRR1 motif
LRR1_EXAMPLE = "ALALAANAAAALAAAAFA"  # fits xLxLxxNxxxxLxxxxFx exactly
LRRV_FILLER = "G" * 24


def make_protein(nterm=NTERM_FILLER, lrr1=LRR1_EXAMPLE, middle=LRRV_FILLER,
                 stalk_head=STALK_HEAD):
    return nterm + lrr1 + middle + stalk_head


def make_orf_nt(protein=None, frame_shift=0):
    protein = make_protein() if protein is None else protein
    return (
        "G" * frame_shift
        + back_translate(protein)
        + JUNCTION_BASES
        + cr.revcomp(cr.RT_ANNEAL_ARM)
    )


def make_read(bc="ATAAAT", umi="ACGTACGTACGT", orf_nt=None, prefix=cr.BC_PREFIX,
              rev_bc="ATATAT", reverse=False):
    """Assemble one synthetic CCS read with the architecture from CONTRACT.md."""
    orf_nt = make_orf_nt() if orf_nt is None else orf_nt
    read = (
        prefix
        + bc
        + cr.FWD_PRIMER_BODY
        + orf_nt
        + cr.revcomp(umi)
        + cr.revcomp(cr.REV_PRIMER_BODY)
        + cr.revcomp(rev_bc)
        + cr.revcomp(cr.BC_PREFIX)
    )
    return cr.revcomp(read) if reverse else read


def write_fastq(path, reads):
    with open(path, "w") as fh:
        for name, seq in reads:
            fh.write("@%s\n%s\n+%s\n%s\n" % (name, seq, name, "~" * len(seq)))


def run_pipeline(reads, extra_argv=()):
    """Run the whole stage on synthetic reads; return (rows, stats)."""
    tmp = tempfile.mkdtemp(prefix="stage1-test-")
    fq = os.path.join(tmp, "in.fastq")
    out = os.path.join(tmp, "molecules.tsv")
    stats = os.path.join(tmp, "stats.json")
    write_fastq(fq, reads)
    argv = ["--in", fq, "--out", out, "--stats", stats] + list(extra_argv)
    args = cr.build_parser().parse_args(argv)
    rows, counters = cr.run(args)
    cr.write_tsv(rows, out)
    with open(out) as fh:
        lines = [l.rstrip("\n").split("\t") for l in fh]
    with open(stats, "w") as fh:
        json.dump(cr.summarise(counters, rows), fh)
    return rows, cr.summarise(counters, rows), lines


# ---------------------------------------------------------------------------

class TestSequenceBasics(unittest.TestCase):
    def test_codon_table_is_the_standard_code(self):
        self.assertEqual(len(cr.CODON_TABLE), 64)
        self.assertEqual(cr.CODON_TABLE["ATG"], "M")
        self.assertEqual(cr.CODON_TABLE["TTT"], "F")
        self.assertEqual(cr.CODON_TABLE["GGG"], "G")
        self.assertEqual(cr.CODON_TABLE["TGG"], "W")
        for stop in ("TAA", "TAG", "TGA"):
            self.assertEqual(cr.CODON_TABLE[stop], "*")
        self.assertEqual(sum(1 for v in cr.CODON_TABLE.values() if v == "*"), 3)
        self.assertEqual(sum(1 for v in cr.CODON_TABLE.values() if v == "L"), 6)

    def test_revcomp(self):
        self.assertEqual(cr.revcomp("ACGT"), "ACGT")
        self.assertEqual(cr.revcomp("AAAC"), "GTTT")
        self.assertEqual(cr.revcomp(cr.revcomp(cr.FWD_PRIMER_BODY)),
                         cr.FWD_PRIMER_BODY)

    def test_translate_handles_trailing_partial_codon_and_n(self):
        self.assertEqual(cr.translate("ATGTTTTGA"), "MF*")
        self.assertEqual(cr.translate("ATGTTTTG"), "MF")
        self.assertEqual(cr.translate("ATGNNNTTT"), "MXF")

    def test_back_translate_round_trips(self):
        protein = make_protein()
        self.assertEqual(cr.translate(back_translate(protein)), protein)

    def test_motif_to_regex(self):
        rx = cr.motif_to_regex("xLxLxxNxxxxLxxxxFx")
        self.assertTrue(rx.search(LRR1_EXAMPLE))
        self.assertFalse(rx.search("A" * 18))
        self.assertEqual([m.start() for m in rx.finditer("Q" + LRR1_EXAMPLE)], [1])


class TestApproximateMatching(unittest.TestCase):
    def test_hamming_at_most_caps(self):
        self.assertEqual(cr.hamming_at_most("AAAA", "AAAA", 3), 0)
        self.assertEqual(cr.hamming_at_most("AAAA", "AATA", 3), 1)
        self.assertEqual(cr.hamming_at_most("AAAA", "TTTT", 3), 3)

    def test_find_with_mismatches(self):
        hay = "CCCC" + cr.FWD_PRIMER_BODY + "GGGG"
        self.assertEqual(cr.find_with_mismatches(hay, cr.FWD_PRIMER_BODY, 0), 4)
        mutated = cr.FWD_PRIMER_BODY[:5] + "A" + cr.FWD_PRIMER_BODY[6:]
        hay2 = "CCCC" + mutated + "GGGG"
        self.assertEqual(cr.find_with_mismatches(hay2, cr.FWD_PRIMER_BODY, 0), -1)
        self.assertEqual(cr.find_with_mismatches(hay2, cr.FWD_PRIMER_BODY, 1), 4)

    def test_find_with_mismatches_is_leftmost(self):
        hay = cr.FWD_PRIMER_BODY + "AAA" + cr.FWD_PRIMER_BODY
        self.assertEqual(cr.find_with_mismatches(hay, cr.FWD_PRIMER_BODY, 2), 0)

    def test_best_motif_match_exact_and_within_tolerance(self):
        protein = "Q" * 10 + cr.STALK_MOTIF + "*"
        self.assertEqual(cr.best_motif_match(protein, cr.STALK_MOTIF, 3), (0, 10))
        one = cr.STALK_MOTIF[:4] + "W" + cr.STALK_MOTIF[5:]
        d, i = cr.best_motif_match("Q" * 10 + one, cr.STALK_MOTIF, 3)
        self.assertEqual((d, i), (1, 10))
        two = "W" + cr.STALK_MOTIF[1:14] + "W" + cr.STALK_MOTIF[15:]
        d, i = cr.best_motif_match("Q" * 10 + two, cr.STALK_MOTIF, 3)
        self.assertEqual((d, i), (2, 10))

    def test_best_motif_match_reports_the_cap_at_three_or_more(self):
        three = ("W" + cr.STALK_MOTIF[1:10] + "W" + cr.STALK_MOTIF[11:20]
                 + "W" + cr.STALK_MOTIF[21:])
        d, _ = cr.best_motif_match("Q" * 10 + three, cr.STALK_MOTIF, 3)
        self.assertEqual(d, 3)
        d, i = cr.best_motif_match("Q" * 60, cr.STALK_MOTIF, 3)
        self.assertEqual((d, i), (3, -1))

    def test_best_motif_match_on_too_short_protein(self):
        self.assertEqual(cr.best_motif_match("MF", cr.STALK_MOTIF, 3), (3, -1))


class TestArchitecture(unittest.TestCase):
    def test_stalk_tail_is_encoded_by_the_rt_arm(self):
        """The premise of the whole stage: the stalk motif runs off the end of the
        inter-primer insert and into the RT oligo's annealing arm."""
        tail = cr.translate(JUNCTION_BASES + cr.revcomp(cr.RT_ANNEAL_ARM))
        self.assertEqual(tail, cr.STALK_MOTIF[-7:] + "*")
        self.assertEqual(cr.translate(make_orf_nt()),
                         make_protein() + cr.STALK_MOTIF[-7:] + "*")

    def test_orient_forward_reverse_both_and_none(self):
        fwd = make_read()
        oriented, idx, status = cr.orient(fwd, 0)
        self.assertEqual(status, "forward")
        self.assertEqual(oriented, fwd)
        self.assertEqual(idx, len(cr.BC_PREFIX) + 6)

        rev = make_read(reverse=True)
        oriented, idx, status = cr.orient(rev, 0)
        self.assertEqual(status, "reverse")
        self.assertEqual(oriented, fwd)

        chimera = fwd + cr.revcomp(fwd)
        self.assertEqual(cr.orient(chimera, 0)[2], "both")
        self.assertEqual(cr.orient("ACGT" * 50, 0), (None, None, "none"))

    def test_both_orientations_give_the_same_molecule(self):
        rows_f, _, _ = run_pipeline([("f", make_read())])
        rows_r, _, _ = run_pipeline([("r", make_read(reverse=True))])
        self.assertEqual(len(rows_f), 1)
        self.assertEqual(rows_f[0]["aa_seq"], rows_r[0]["aa_seq"])
        self.assertEqual(rows_f[0]["animal_bc"], rows_r[0]["animal_bc"])


class TestDemux(unittest.TestCase):
    def test_all_six_barcodes_are_assigned(self):
        for bc in cr.ANIMAL_BARCODES:
            read = make_read(bc=bc)
            oriented, idx, _ = cr.orient(read, 0)
            self.assertEqual(cr.demux(oriented, idx), bc)

    def test_unknown_barcode_is_rejected(self):
        read = make_read(bc="CCCCCC")
        oriented, idx, _ = cr.orient(read, 0)
        self.assertIsNone(cr.demux(oriented, idx))

    def test_truncated_tat_prefix_is_rejected_at_the_default(self):
        """A read beginning partway through TAT is the dominant demux loss on the
        real slice. At --bc-prefix-min 3 it is rejected; at 0 it is recovered."""
        for prefix in ("AT", "T", ""):
            read = make_read(prefix=prefix)
            oriented, idx, _ = cr.orient(read, 0)
            self.assertIsNone(cr.demux(oriented, idx, 3), prefix)
            self.assertEqual(cr.demux(oriented, idx, 0), "ATAAAT", prefix)
        read = make_read(prefix="AT")
        oriented, idx, _ = cr.orient(read, 0)
        self.assertEqual(cr.demux(oriented, idx, 2), "ATAAAT")
        self.assertIsNone(cr.demux(oriented, idx, 3))

    def test_barcode_is_never_matched_with_mismatches(self):
        """ATAAAT and ATTTAT are each other's reverse complement and each differs
        from ATATAT by one base, so an off-by-one barcode must not be assigned
        even when the primer body is matched with tolerance."""
        read = make_read(bc="ATAGGT")
        oriented, idx, _ = cr.orient(read, 2)
        self.assertIsNone(cr.demux(oriented, idx, 3))
        self.assertIsNone(cr.demux(oriented, idx, 0))

    def test_primer_body_mismatch_tolerance_rescues_a_substituted_primer(self):
        body = cr.FWD_PRIMER_BODY[:9] + "A" + cr.FWD_PRIMER_BODY[10:]
        read = cr.BC_PREFIX + "ATAAAT" + body + make_orf_nt() + \
            cr.revcomp("ACGTACGTACGT") + cr.revcomp(cr.REV_PRIMER_BODY) + "AAAAAAAAA"
        self.assertEqual(cr.orient(read, 0)[2], "none")
        oriented, idx, status = cr.orient(read, 1)
        self.assertEqual(status, "forward")
        self.assertEqual(cr.demux(oriented, idx, 3), "ATAAAT")


class TestUmi(unittest.TestCase):
    def test_umi_is_recovered_in_rt_oligo_sense(self):
        umi = "ACGTTGCAGGAT"
        read = make_read(umi=umi)
        oriented, idx, _ = cr.orient(read, 0)
        got = cr.extract_umi_and_orf_span(oriented, idx, cr.UMI_LEN, 0)
        self.assertIsNotNone(got)
        self.assertEqual(got[0], umi)
        self.assertEqual(got[1], make_orf_nt())

    def test_orf_span_includes_the_rt_arm(self):
        oriented, idx, _ = cr.orient(make_read(), 0)
        _, orf_nt = cr.extract_umi_and_orf_span(oriented, idx, cr.UMI_LEN, 0)
        self.assertTrue(orf_nt.endswith(cr.revcomp(cr.RT_ANNEAL_ARM)))

    def test_wrong_umi_length_is_rejected_rather_than_shifted(self):
        for bad in ("ACGTACGTACG", "ACGTACGTACGTA"):
            read = make_read(umi=bad)
            oriented, idx, _ = cr.orient(read, 0)
            self.assertIsNone(
                cr.extract_umi_and_orf_span(oriented, idx, cr.UMI_LEN, 0), bad
            )

    def test_missing_reverse_primer_body_is_rejected(self):
        read = (cr.BC_PREFIX + "ATAAAT" + cr.FWD_PRIMER_BODY + make_orf_nt()
                + cr.revcomp("ACGTACGTACGT") + "TTTTTTTTTTTTTTTTT")
        oriented, idx, _ = cr.orient(read, 0)
        self.assertIsNone(cr.extract_umi_and_orf_span(oriented, idx, cr.UMI_LEN, 0))

    def test_duplicate_umis_collapse_to_one_molecule(self):
        reads = [
            ("r1", make_read(umi="ACGTACGTACGT")),
            ("r2", make_read(umi="ACGTACGTACGT")),
            ("r3", make_read(umi="TTTTACGTACGT")),
        ]
        rows, stats, _ = run_pipeline(reads)
        self.assertEqual(stats["umi_resolved"], 3)
        self.assertEqual(stats["umi_collapsed_reads"], 1)
        self.assertEqual(stats["after_umi_collapse"], 2)
        self.assertEqual(len(rows), 2)

    def test_collapse_keeps_the_longest_span_deterministically(self):
        long_orf = make_orf_nt(make_protein(middle=LRRV_FILLER * 2))
        reads = [
            ("zzz_short", make_read(umi="ACGTACGTACGT")),
            ("aaa_long", make_read(umi="ACGTACGTACGT", orf_nt=long_orf)),
        ]
        rows, _, _ = run_pipeline(reads)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["read_id"], "aaa_long")
        rows2, _, _ = run_pipeline(list(reversed(reads)))
        self.assertEqual(rows2[0]["read_id"], "aaa_long")

    def test_umi_scope_separates_animals_by_default(self):
        reads = [
            ("r1", make_read(bc="ATAAAT", umi="ACGTACGTACGT")),
            ("r2", make_read(bc="ATTTAT", umi="ACGTACGTACGT")),
        ]
        _, stats, _ = run_pipeline(reads)
        self.assertEqual(stats["after_umi_collapse"], 2)
        _, stats_global, _ = run_pipeline(reads, ["--umi-scope", "global"])
        self.assertEqual(stats_global["after_umi_collapse"], 1)


class TestFrameAndStalk(unittest.TestCase):
    def test_frame_is_chosen_by_the_stalk_motif(self):
        for shift in (0, 1, 2):
            orf = make_orf_nt(frame_shift=shift)
            frame, dist, protein, start = cr.call_frame(
                orf, cr.STALK_MOTIF, cr.STALK_MAX_DIFF
            )
            self.assertEqual(frame, shift)
            self.assertEqual(dist, 0)
            self.assertEqual(protein[start:start + len(cr.STALK_MOTIF)],
                             cr.STALK_MOTIF)

    def test_stalk_absent_reports_the_cap_distance(self):
        orf = back_translate("Q" * 120)
        _, dist, _, start = cr.call_frame(orf, cr.STALK_MOTIF, cr.STALK_MAX_DIFF)
        self.assertEqual(dist, cr.STALK_MAX_DIFF)
        self.assertEqual(start, -1)

    def test_two_residue_differences_kept_three_dropped(self):
        """The paper's rule verbatim: remove sequences that did not carry or were
        'within 3 or more residue differences of' the stalk."""
        def mutated_head(positions):
            head = list(STALK_HEAD)
            for p in positions:
                head[p] = "W" if head[p] != "W" else "Y"
            return "".join(head)

        for positions, expect_kept in (((), 1), ((0,), 1), ((0, 5), 1),
                                       ((0, 5, 10), 0)):
            protein = make_protein(stalk_head=mutated_head(positions))
            read = make_read(orf_nt=make_orf_nt(protein))
            rows, stats, _ = run_pipeline([("r", read)])
            self.assertEqual(len(rows), expect_kept, positions)
            self.assertEqual(stats["dropped_no_stalk"], 1 - expect_kept, positions)

    def test_emitted_protein_ends_at_the_stalk_motif(self):
        rows, _, _ = run_pipeline([("r", make_read())])
        self.assertTrue(rows[0]["aa_seq"].endswith(cr.STALK_MOTIF))
        self.assertNotIn("*", rows[0]["aa_seq"])


class TestFilters(unittest.TestCase):
    def test_premature_stop_dropped_by_default_and_kept_on_request(self):
        protein = make_protein(middle=LRRV_FILLER[:12] + "*" + LRRV_FILLER[13:])
        read = make_read(orf_nt=make_orf_nt(protein))
        rows, stats, _ = run_pipeline([("r", read)])
        self.assertEqual(stats["premature_stop"], 1)
        self.assertEqual(stats["dropped_premature_stop"], 1)
        self.assertEqual(rows, [])
        rows2, stats2, _ = run_pipeline([("r", read)], ["--keep-premature-stop"])
        self.assertEqual(stats2["premature_stop"], 1)
        self.assertEqual(stats2["dropped_premature_stop"], 0)
        self.assertEqual(len(rows2), 1)

    def test_premature_stop_is_reported_per_frame(self):
        """Frame is attributed so that an upstream indel, which shifts the frame and
        manufactures stops, is distinguishable from a stop in the primer-defined
        frame. Rohan's VLRB result -- 98.8% of apparent premature stops in this run
        are sequencing error, over 160,996 UMI families with >=2 reads -- means a
        raw stop count must not be read as a non-productive population."""
        protein = make_protein(middle=LRRV_FILLER[:12] + "*" + LRRV_FILLER[13:])
        read = make_read(orf_nt=make_orf_nt(protein, frame_shift=2))
        _, stats, _ = run_pipeline([("r", read)])
        self.assertEqual(stats["premature_stop_by_frame"], {"2": 1})

    def test_missing_lrr1_is_dropped_not_repaired(self):
        protein = make_protein(lrr1="Q" * 18)
        read = make_read(orf_nt=make_orf_nt(protein))
        rows, stats, _ = run_pipeline([("r", read)])
        self.assertEqual(rows, [])
        self.assertEqual(stats["dropped_no_lrr1"], 1)

    def test_insufficient_nterm_room_is_dropped(self):
        protein = make_protein(nterm="A" * 10, middle=LRRV_FILLER * 3)
        read = make_read(orf_nt=make_orf_nt(protein))
        rows, stats, _ = run_pipeline([("r", read)])
        self.assertEqual(rows, [])
        self.assertEqual(stats["dropped_nterm_too_short"], 1)
        rows2, _, _ = run_pipeline([("r", read)], ["--min-nterm-aa", "10"])
        self.assertEqual(len(rows2), 1)

    def test_nterm_room_boundary(self):
        protein = make_protein(nterm="A" * 45)
        read = make_read(orf_nt=make_orf_nt(protein))
        self.assertEqual(len(run_pipeline([("r", read)],
                                          ["--min-nterm-aa", "45"])[0]), 1)
        self.assertEqual(len(run_pipeline([("r", read)],
                                          ["--min-nterm-aa", "46"])[0]), 0)

    def test_short_span_rejected_before_translation(self):
        protein = make_protein(nterm="A" * 45, middle="")
        read = make_read(orf_nt=make_orf_nt(protein))
        _, stats, _ = run_pipeline([("r", read)], ["--min-orf-nt", "100000"])
        self.assertEqual(stats["orf_too_short"], 1)

    def test_ambiguous_base_in_the_orf_is_dropped(self):
        orf = make_orf_nt()
        orf = orf[:150] + "N" + orf[151:]
        rows, stats, _ = run_pipeline([("r", make_read(orf_nt=orf))])
        self.assertEqual(rows, [])
        self.assertEqual(stats["dropped_ambiguous_base"], 1)


class TestOutput(unittest.TestCase):
    def test_header_matches_the_contract_exactly(self):
        _, _, lines = run_pipeline([("r", make_read())])
        self.assertEqual(
            lines[0],
            ["read_id", "animal_bc", "frame", "nt_len", "aa_len", "aa_seq"],
        )

    def test_row_fields(self):
        orf = make_orf_nt()
        rows, _, lines = run_pipeline([("read/1/ccs", make_read(orf_nt=orf))])
        self.assertEqual(len(lines), 2)
        read_id, bc, frame, nt_len, aa_len, aa_seq = lines[1]
        self.assertEqual(read_id, "read/1/ccs")
        self.assertEqual(bc, "ATAAAT")
        self.assertEqual(frame, "0")
        self.assertEqual(int(nt_len), len(orf))
        self.assertEqual(int(aa_len), len(aa_seq))
        self.assertEqual(aa_len, str(len(make_protein()) + 7))
        self.assertEqual(aa_seq, make_protein() + cr.STALK_MOTIF[-7:])

    def test_no_row_contains_a_tab_or_newline(self):
        rows, _, lines = run_pipeline([("r", make_read())])
        for line in lines:
            self.assertEqual(len(line), 6)

    def test_rows_are_ordered_deterministically(self):
        reads = [("r0", make_read(umi="AAAAACGTACGT")),
                 ("r1", make_read(umi="CCCCACGTACGT")),
                 ("r2", make_read(umi="GGGGACGTACGT"))]
        first = [r["read_id"] for r in run_pipeline(reads)[0]]
        second = [r["read_id"] for r in run_pipeline(list(reversed(reads)))[0]]
        self.assertEqual(first, second)
        self.assertEqual(len(first), 3)

    def test_stats_carries_the_published_targets_unaltered(self):
        _, stats, _ = run_pipeline([("r", make_read())])
        self.assertEqual(stats["published_targets_read_off_paper"]["hifi_reads"],
                         3199280)
        self.assertEqual(
            stats["published_targets_read_off_paper"]["after_trim_demux"], 2850500
        )
        self.assertEqual(
            stats["published_targets_read_off_paper"]["after_umi_collapse"], 2065676
        )


class TestFastqParsing(unittest.TestCase):
    def test_truncated_record_raises(self):
        tmp = tempfile.mkdtemp(prefix="stage1-test-")
        path = os.path.join(tmp, "bad.fastq")
        with open(path, "w") as fh:
            fh.write("@r1\nACGT\n")
        with self.assertRaises(ValueError):
            list(cr.read_fastq(path))

    def test_missing_at_sign_raises(self):
        tmp = tempfile.mkdtemp(prefix="stage1-test-")
        path = os.path.join(tmp, "bad.fastq")
        with open(path, "w") as fh:
            fh.write("r1\nACGT\n+\n~~~~\n")
        with self.assertRaises(ValueError):
            list(cr.read_fastq(path))

    def test_read_id_is_the_header_up_to_whitespace(self):
        tmp = tempfile.mkdtemp(prefix="stage1-test-")
        path = os.path.join(tmp, "ok.fastq")
        write_fastq(path, [("m1/2/ccs extra fields", "ACGT")])
        self.assertEqual(list(cr.read_fastq(path)), [("m1/2/ccs", "ACGT")])

    def test_lowercase_input_is_upcased(self):
        tmp = tempfile.mkdtemp(prefix="stage1-test-")
        path = os.path.join(tmp, "lower.fastq")
        write_fastq(path, [("r", make_read().lower())])
        _, seq = next(iter(cr.read_fastq(path)))
        self.assertEqual(cr.orient(seq, 0)[2], "forward")


if __name__ == "__main__":
    unittest.main(verbosity=2)
