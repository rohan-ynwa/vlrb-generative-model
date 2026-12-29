# Data contract between pipeline stages

Every stage reads and writes TSV with a header. Stages are independent executables
taking `--in` and `--out`. No stage mutates its input.

## Stage 1 — reads to full-length receptors   (src/call_receptors.py)
in : FASTQ from fastq-dump
out: molecules.tsv  read_id, animal_bc, frame, nt_len, aa_len, aa_seq
Rules: demultiplex on TAT+6nt barcode (6 known barcodes, below); collapse by 12nt UMI;
translate three frames; keep molecules carrying the invariant stalk and both caps;
discard anything missing a cap, do not repair.

## Stage 2 — receptors to modules            (src/segment_motif.py, src/segment_pfam.py)
in : molecules.tsv
out: modules.tsv  read_id, animal_bc, slot_index, slot_type, start, end, aa_seq
slot_type in {LRR-NT, LRR1, LRRv, CP, LRR-CT, loop}; stalk and signal peptide
annotated then excluded from scoring. Two independent annotators, same output schema.

## Stage 3 — modules to tokens               (src/build_vocab.py)
in : modules.tsv
out: tokens.tsv  read_id, animal_bc, slot_index, slot_type, token_id
plus vocab.tsv   token_id, slot_type, representative_aa, n_train_tokens

## Stage 4 — gate 3                          (src/slot_mi.py)
in : tokens.tsv
out: mi.json  pairwise debiased mutual information between slot types

## The six animal barcodes (measured from all 3,199,280 reads, this repo)
ATAAAT 460346 | ATTTAT 458272 | ATACAT 363071
ATATAT 349734 | ATTAAT 335259 | ATAGAT 325423

## Published targets to validate against (Zia et al. 2024, read off the paper)
3,199,280 HiFi reads -> 2,850,500 after trim+demux -> 2,065,676 after UMI collapsing
-> 15,421 near-duplicate UMIs removed -> 1,874,840 after primer/UMI removal
-> 68,994 premature-stop sequences removed -> 1,221,326 after stalk-motif filtering
-> 529,812 unique protein per animal -> 507,227 after LRR1 detection
-> 507,102 after LRRV -> 505,538 after LRR-CT loop
-> minus 26,222 (LRRv != 24aa), 16,796 (LRR1 != 18aa), 46,485 (LRR-NT != 31aa),
   1,134 (stalk != 87aa), 133 (SP != 21aa), 806 (CP != 11aa)
-> 413,962 unique VLRB sequences, 34,634 to 107,316 per animal

Module lengths are therefore fixed: LRR-NT 31, LRR1 18, LRRv 24, CP 11, SP 21, stalk 87.

## Primer / oligo structure (verbatim from the paper's Methods)
RT      5'-TATTTCCAGCACACTGGATCAG [12nt UMI] TCAACGTTTCCTGCAGAGGGCG-3'
PCR fwd 5'-TAT [6nt barcode] gtggatcaagtggatcgc-3'
PCR rev 5'-TAT [6nt barcode] CCAGCACACTGGATCAG-3'

## Rule
Never write a number into a doc or a comment that was not measured by code in this
folder or read off the paper. Everything above was measured or read off; mark anything
new as measured, and say what measured it.

## Motifs, verbatim from Zia et al. Methods (the ONLY four literal patterns in the paper)

LRR1          xLxLxxNxxxxLxxxxFx          18 chars, matches the 18 aa filter
LRRv          xLxxLxxLxLx                 11 chars
stalk         DCGKPACTTLLNCANFLSCLCSTCALCRKR   30 aa, but the length filter is 87 aa
LRR-CT loop   Wxxx-loop-xxC               positional schema, not a residue consensus

## Detection rules, verbatim

LRR1: "a 30-residue sliding window to scan VLRs from the end of SP to the CP", aligning
"the 24 aa resulting peptide with the LRR1 motif using ClustalW"; accept on identity at
the 5 conserved residues (L, L, N, L, F) with at most 6 gaps. Survivors 507,227.
NOTE: the paper prints this predicate inverted ("detected LRR1 if the alignment did not
result in identical residues"). The negation is the only reading consistent with the
discard step, but the paper never states the intended polarity. Treat as an assumption
and label it as one in code.

LRRv: scan "from the end of LRR1 to CP" for "any peptide sequence with minimum length of
15 aa" aligning to the LRRv motif, "requiring an exact match with conserved leucine
residues in the motif and a maximum of 10 alignment gaps". Survivors 507,102.

LRR-CT loop: region between CP and stalk aligned to "a randomly selected set of 50 VLRs"
as template; loop runs from +4 of the upstream conserved W to -3 of the downstream
conserved C. Survivors 505,538.

stalk: remove sequences that "did not carry or were within 3 or more residue differences
of the invariant VLRB C-terminal stalk region". Survivors 1,221,326.

## NOT STATED IN THE PAPER. Do not invent these.

- LRR-NT, CP, LRR-CT and SP have no motif or consensus at all. Only length filters.
- How SP and LRR-NT boundaries were called. Not stated at all.
- Numeric leucine positions inside the 24 aa LRRv module.
- Sliding-window stride, and how the 24 aa peptide is taken from a 30-residue window.
- Aligner and parameters for the LRRv and LRR-CT steps; ClustalW's settings.
- Identity of the 50 template VLRs, or the random seed.
- Where the 30 aa stalk motif sits inside the 87 aa stalk.
- Any Pfam or HMM involvement. The paper uses none; PF00560 here is our independent
  check by design, so there is no published HMM baseline to reproduce.

Consequence: four of seven module types cannot be called by motif. Their boundaries
follow by construction from the fixed lengths once LRR1, LRRv, the loop and the stalk
are located. Implement them that way and say so; do not present it as the paper's method.

## Two discrepancies to carry forward

1. proposal.tex (Section 2, Data) describes the segmentation as one 30-residue sliding
   window aligning a 24 aa peptide "requiring exact matches at the conserved leucines".
   That conflates two different steps: the window and ClustalW belong to LRR1, whose
   criterion is identity at L, L, N, L, F; the leucine-exactness belongs to LRRv. Fix
   the proposal.

2. The paper distinguishes LRRv from a single terminal LRRve module (Figure 1A: "0-9
   variable LRRv" plus "a single LRRve"). The proposal's slot set has no LRRve. Figure 5A
   implies the 2.17 mean includes it. Decide whether LRRve is its own slot type before
   the vocabulary is frozen.

3. Table 1 gives LRR-NT and LRR1 near-identical cluster counts at every threshold
   (2,393 vs 2,394 at 95%). That may be a column artifact in the source. The proposal's
   sparsity analysis uses both numbers, so do not treat them as independent evidence.

## Architecture, from Figure 1A
SP, LRR-NT, LRR1, 0-9 LRRv, a single LRRve, CP, LRR-CT, stalk.
Protein length 238-438 aa including stalk, "grouped in multiples of approximate 24 aa".

## Gate 2 scoring, fixed before either annotator is scored

PF00560 is a 23-position generic repeat model. It anchors to the LxxLxLxxN core, not to
a module boundary, so its reported start sits a constant unknown offset from the true
boundary. Scoring boundary agreement naively would report near-zero agreement for a
correct annotator. Gate 2 is therefore scored in three parts, in this order:

1. MODULE COUNT agreement, per molecule. Phase-invariant, so this is the primary figure.
2. PHASE ESTIMATION. On real sequences, take the modal signed difference between the two
   annotators' starts for matched LRRv modules. Report the mode, its spread, and the
   fraction of hits within one residue of it. A tight distribution means the annotators
   agree up to a constant and the offset is an artifact of the model width.
3. BOUNDARY agreement AFTER subtracting the estimated phase. Report exact agreement and
   agreement within one residue, both with the phase stated.

A tight phase distribution with high post-correction agreement passes. A diffuse phase
distribution is a real disagreement and fails, regardless of what part 1 shows.

PF00560 cannot hit the 11 aa CP, so the final LRRv before CP systematically abstains.
Exclude the terminal LRRv from boundary scoring and say how many were excluded.

## Open risks carried into Stage 2 and Gate 3

STAGE 1 DOES NOT TEST LRR-CT. "Both caps" is implemented as stalk + LRR1 + N-terminal
room. A molecule with a garbled LRR-CT but an intact stalk passes. So Stage 1's kept
count is an UPPER BOUND on full-length receptors. Stage 2 must enforce the
Wxxx-loop-xxC schema or the overcount propagates into the vocabulary. 2.0% of kept
molecules already fall outside the paper's 238-438 aa range, which is where that
leakage shows.

THE RT OLIGO'S ANNEALING ARM LIES INSIDE THE STALK CODING SEQUENCE. The last 7 residues
of the 30 aa stalk motif are encoded by the primer-binding site, not by the insert
between primers. Translating only the inter-primer insert finds the motif in 1 of 6708
UMI-complete reads; translating through the arm finds it in 5773. Stage 1 translates
through the arm. Anything downstream that re-derives coordinates must account for this.

PRIMER-BODY MISMATCH TOLERANCE RECOVERS ZERO READS, measured at tolerance 1 and 2. CCS
errors here are indels and the loss is 5' truncation inside TAT, not substitution. Yield
is governed by --bc-prefix-min instead: 3 gives 70.6%, 0 gives 86.1%. Default stays 3 so
the six barcode counts in this contract reproduce.

GATE 3's ESTIMATOR ERRS DOWNWARD UNDER DEPENDENCE. The permutation null removes the bias
of an INDEPENDENT table; a dependent table of the same size occupies fewer cells, so it
over-subtracts. Measured recovery against tokens per type: 0.56 at median 2, 0.82 at 47,
0.92 at 113. That is the dangerous direction for a gate, since it argues for closing when
the truth is open. The shipped mitigation is a per-pair power calibration that plants a
dependence of exactly delta-star at the corpus's own marginals and measures recovery, then
divides the bound's upper limit by it. The gate closes only if that corrected envelope is
below delta-star. Do not run with --no-calibration when scoring the real gate.
Consequence: the vocabulary rule's m >= 50 floor is also what keeps this estimator honest.

PAIRWISE MI IS NOT A STRICT UPPER BOUND ON TOTAL DEPENDENCE. Parity-like structure has
zero pairwise MI and positive joint dependence, so the gate can close on a dependence no
pairwise table sees. The proposal prescribes the pairwise sum, so this is a known and
accepted limit of the gate, not a defect. State it wherever the gate result is reported.

## Gate 2, measured on the 10,000-read slice

Result: FAIL under the thresholds set above (phase tight >= 0.80, agreement >= 0.80).

  LRRv count agreement   exact 0.380, within one module 0.893  (2,805 molecules)
  phase                  mode +4, 50.7% at the mode, 63.4% within one of it
                         secondary peaks at -18 (25%) and -20 (9%)
  boundary after phase   exact 0.446, within one residue 0.553

READ IT THIS WAY. The +4 mode is real and expected: PF00560 is 23 positions wide and
anchors to the LxxLxLxxN core, so it starts four residues inside a 24 aa module. Half the
hits sit exactly there. The secondary peaks are one module period away, which is the
signature of one annotator calling a module the other does not.

THE CAUSE IS METHODOLOGICAL, NOT A BUG. The paper's LRRv rule is exact identity at the
conserved leucines, so segment_motif.py rejects a module carrying a substituted leucine.
PF00560 is a probabilistic model and accepts it. Strict and tolerant annotators disagree
exactly where substitutions fall, and that is what the tail measures. A greedy whole-region
scan was tried as a fix, moved the mean LRRv from 2.005 to 2.037, admitted spurious matches
in low-complexity sequence, and was reverted.

WHAT THIS MEANS FOR THE PROJECT. PF00560 is a weak check here: it covers 15.4% of sequence,
its median bit score is 9.9, and it cannot see CP, LRR-CT, the loop, SP or the stalk at all.
It is not a credible adjudicator of a 24 aa module boundary. Before treating this as a real
annotation failure, run the sensitivity the proposal already pre-specifies, which is to
recompute the primary endpoint under the second annotation and see whether the result moves.
If the endpoint is stable across both, the disagreement is immaterial to the claim. The
alternative structure-aware annotator the proposal names as a fallback is the other option.

Unblocked regardless: the vocabulary and Gate 3 can be built on the primary annotation, and
the Gate 2 number is reported as a limitation rather than a stop.

## Stage 2 primary annotator, measured on the same slice

  molecules in 3,334, annotated 2,991, modules out 21,687
  rejected: no_lrrv 342, no_loop 1
  annotated without SP and LRR-NT (N-terminus occluded by the primer): 2,624
  LRRv per molecule: mean 2.0053, mode 2, histogram 1:914 2:1384 3:502 4:154 5:28 6:9

Zia et al. report a mean of 2.17 and state that two LRRv units are most frequent. Mode
recovered exactly; mean 0.16 low, consistent with their count including the terminal LRRve
which this annotator does not separate. Only one molecule in 3,334 failed the loop schema,
so the LRR-CT gap Stage 1 leaves open is small on this slice.

## Gate 3, measured on 60,536 molecules (provisional vocabulary)

PASS. The gate is open.

  bias-corrected dependence   7.8752 bits per molecule  (95% lower 7.7859)
  margin delta-star            0.5047 bits   = max(0.5, 0.025 * H_0), H_0 = 20.186
  inherited component          0.1279 bits
  permutation p                0.005  (200 within-animal shuffles)

The bound clears the margin by roughly fifteen times, and the inherited component is
1.6% of it. That second number is the one that matters for the claim: the within-animal
shuffle leaves an animal's inherited cassettes intact and destroys only which modules
travel together, so the gap between the within and across shuffles is what an animal's
genome contributes. Almost none of the signal is inherited co-occurrence.

PROVISIONAL, and must not be reported as the gate result. The vocabulary was forced to
tau = 0.70 because the selection rule did not fire at this corpus size: the median
tokens per type peaked at 24 against the rule's floor of 50. The rule needs the full
library. The margin here is wide enough that a rule-selected vocabulary is unlikely to
close the gate, but that is an expectation, not a measurement.

H_0 = 20.186 bits per molecule was measured on the training animals of this fold from
the same token table, not taken from any document.

## Known blocker before a full-library run

build_vocab.py clusters by comparing each unique sequence against every same-length
representative. That is quadratic in the number of clusters and does not finish on
1.76M modules; it was killed after 11 minutes at 800k reads and ran 108 s on a quarter
of that. CD-HIT and MMseqs2 avoid this with a k-mer prefilter, and this clusterer needs
one before the full library is attempted. Geometric growth of the representative buffer
is already in place; the prefilter is the remaining piece.

## Full library, stages 1 and 2 (all 3,199,280 reads)

  reads                3,199,280   exact match to the SRA record
  after trim + demux   2,286,433   paper 2,850,500  (80.2% of it)
  after UMI collapse   1,614,529   paper 2,065,676  (78.2%)
  premature stop       272,525     paper 68,994     (4.0x MORE, see below)
  molecules kept       1,095,811
  annotated            974,254     modules 7,074,896
  rejected             no_lrrv 120,830, no_loop 727
  mean LRRv/molecule   2.0054      paper 2.17, mode two

  barcode split  ATAAAT 459,630  ATTTAT 457,175  ATACAT 361,935
                 ATATAT 348,921  ATTAAT 334,386  ATAGAT 324,386
  matches the independent raw-read scan in this contract to within 0.2%.

THE PREMATURE-STOP GAP IS A FRAME ARTIFACT, NOT A BIOLOGICAL DISAGREEMENT. On the 800k
run the stops split across reading frames as 0:26,266 1:14,842 2:29,535 with frame 1 the
mode, so only about 21% sat in the modal frame. Scaled to the full library that is roughly
57,000 against the paper's 68,994, which is the right order. We drop reads whose frame
selection fails; the paper counts stops in the frame it has already committed to. Separately,
Rohan's own measurement over 160,996 UMI families found 98.8% of apparent stops are
sequencing error, so neither figure should be read as a non-productive population.

Mean LRRv per molecule is stable across three orders of magnitude of input: 2.0053 at
2,991 molecules, 1.9971 at 242,142, 2.0054 at 974,254. The 0.16 shortfall against the
published 2.17 is therefore systematic, not sampling, and is consistent with the paper's
count including the terminal LRRve which this annotator does not separate.

## The pre-registered vocabulary rule does not fire. Full library, measured.

On all 5,975,720 scorable modules, NO slot type satisfies the rule at ANY threshold.
OOV is not the problem; it is satisfied everywhere, from 0.0001 to 0.07 against a 0.05
ceiling. The binding constraint is the median:

  best median tokens per type, by slot
    LRR1    46 at tau 0.70        LRRv     8 at tau 0.75
    CP       3 at tau 0.65        LRR-NT   2 at tau 0.65
    LRR-CT   2 at tau 0.65        loop     2 at tau 0.65

The rule requires 50. LRR1 comes closest at 46 and still fails.

THE DATA IS NOT TOO SPARSE. THE STATISTIC IS WRONG. Measured on LRRv, 1,407,074
training tokens over 53,487 unique sequences:

  tau    types   median   types with >=50 tokens      share of TOKENS they hold
  0.75     758        8   233  (30.7% of types)       99.7%
  0.85   5,876        6   945  (16.1% of types)       97.0%
  0.95  27,999        3   1,976 ( 7.1% of types)      89.2%

At tau 0.85, 97% of all tokens sit in types with at least 50 observations, while the
median type has 6. The vocabulary is heavy-tailed: a fifth of types are singletons and
they drag the median down regardless of corpus size, because new rare types arrive as
fast as counts accumulate on common ones. The median therefore measures the tail, not
whether the model has data to learn from. It was fixed in the proposal before anyone
had measured the distribution it was meant to describe.

CONSEQUENCE, AND IT MUST NOT BE QUIETLY PATCHED. Under the rule exactly as written,
proposal.tex says to report the primary endpoint as uninformative and to omit the
equivalence test. Changing a pre-registered rule after seeing the data is the thing the
pre-registration exists to prevent, so the amendment cannot be made casually and cannot
be made on the basis of what it does to the endpoint.

The honest sequence is: report that the registered rule does not fire and why; state the
amended criterion in terms of token coverage rather than the median, for example the
largest threshold at which types holding at least 95% of training tokens have at least
50 observations each; justify it only by the shape of the distribution, which is
measurable without any model and without touching a test donor; freeze the amendment;
and only then compute the endpoint. The diagnostic above is exactly the evidence that
justification would rest on, and it uses training animals alone.

GATE 3 THEREFORE REMAINS PROVISIONAL. It cannot be rerun on a rule-selected vocabulary
because the rule selects none. The forced tau 0.70 result stands as provisional, and the
7.88 bits against a 0.50 margin is wide enough that the amendment is very unlikely to
close the gate, but that remains an expectation rather than a measurement.

## Why the rule may be amended, and on what evidence

THE GUARD'S OWN JUSTIFICATION DOES NOT APPLY TO WHAT TRIGGERED IT. proposal.tex, in the
vocabulary section, says the endpoint is reported uninformative "since a vocabulary that
coarse cannot carry the dependence the endpoint is defined over." The guard is aimed at a
vocabulary that has been coarsened until its types stop meaning anything. What actually
fired is the opposite condition. At tau 0.85 LRRv has 5,876 types and a fifth of them are
singletons: the vocabulary is too FINE, not too coarse, and the median is held down by a
tail of rare types rather than by types being meaningless. The gate fires for a case the
proposal never contemplated and its stated reason does not describe. That is the ground
for amending, and it restores the gate's intent rather than overriding it.

THE DIAGNOSTIC USED TRAINING ANIMALS ONLY. 1,407,074 LRRv tokens from four animals,
ATAAAT, ATACAT, ATATAT and ATTTAT. The holdout ATAGAT and the validation animal ATTAAT
were both excluded, which is stricter than the rule requires, since the rule defines its
counts over training tokens and uses the validation animal only for OOV. No test donor
influenced the measurement, so the criterion can be amended on this evidence without
having looked at the thing the endpoint is scored on.

THE RULE IS BOXED BETWEEN ITS TWO CLAUSES, FOR LRR1.
  tau 0.70   109 types, median 46   clause 1 fails by 4
  tau 0.65    57 types, median 34   clause 2 fires, under the 100-type floor
Coarsening to lift the median instead pushes the vocabulary under the type floor. The two
clauses close on each other and leave no admissible threshold.

AND THE MEDIAN IS NOT MONOTONIC IN TAU, which the rule implicitly assumes it is.
  LRR1  tau 0.65 -> 0.70 -> 0.75 -> 0.85  median 34 -> 46 -> 24 -> 6   peaks at 0.70
  LRRv  tau 0.65 -> 0.70 -> 0.75 -> 0.85  median  7 ->  7 ->  8 -> 6   peaks at 0.75
Coarsening merges clusters, but it merges the common ones together and leaves the rare
ones apart, so the median can fall as tau falls. "Coarsen further until the median clears
the floor" is therefore not a strategy that works on this data, at any corpus size.

The other five slot types are not boxed; they simply never approach the floor at any
threshold, with best medians of 3, 2, 2, 8 and 2 for CP, LRR-CT, LRR-NT, LRRv and loop.

## Constraints on any amendment

1. It must be a coverage criterion, not a relaxed median. The observed gap is 46 against
   50, eight percent. A floor lowered to 40 is moving the goalpost by just enough to pass
   and will be read that way. Token coverage is defensible because it is a different
   quantity that measures what the guard claims to measure.
2. The threshold must be a conventional round number with a stated rationale, not a number
   chosen to clear a measured value. Reporting 97% coverage and then setting the bar at
   90% is reverse-engineering with extra steps.
3. The amendment is dated and reasoned in a deviations section before the endpoint is
   computed.
4. The pre-registered analysis stays PRIMARY and its failure is reported prominently. The
   amended criterion runs as a clearly labelled secondary. The amended number must never
   be the only one a reader sees.

The specific coverage threshold is Rohan's to choose, from the distribution shape alone.

## Coverage criterion: the full table, and why it is NOT yet frozen

Coverage threshold 0.95, taken from the registered OOV tolerance: proposal.tex fixed
OOV <= 0.05 as the tolerable share of token mass the model cannot use, and training mass
in types too rare to learn from is the same failure class from the other side. Not
derived from any measured value. The 50 survives as the cut point inside the statistic,
the 100-type floor survives unchanged. Only the statistic changes.

Measured on four training animals, holdout and validation both excluded. Columns:
threshold, types, median, coverage, OOV. Arrow marks what "finest admissible" selects.

  CP      0.65  495  3 .9964 .0005   0.70  495  3 .9964 .0005   0.75   848  2 .9942 .0008
          0.85 1683  2 .9897 .0017   0.95 3113  1 .9839 .0055   1.00  3113  1 .9839 .0055 <-
  LRR-CT  0.65  503  2 .9971 .0004   0.70  638  2 .9963 .0006   0.75   846  2 .9953 .0008
          0.85 1712  1 .9916 .0021   0.95 6908  1 .9685 .0091 <- 1.00 38081 1 .8775 .0626
  LRR-NT  0.65  294  2 .9844 .0022   0.70  372  2 .9814 .0024   0.75   586  2 .9741 .0050 <-
          0.85 1180  1 .9482 .0118   0.95 3557  1 .8513 .0690   1.00  5209  1 .8319 .1172
  LRR1    0.65   57 34 .9994 .0000   0.70  109 46 .9989 .0001   0.75   224 24 .9979 .0002
          0.85 1284  6 .9872 .0015   0.95 6585  2 .9609 .0213   1.00  6585  2 .9609 .0213 <-
  LRRv    0.65  270  7 .9991 .0001   0.70  455  7 .9983 .0001   0.75   758  8 .9971 .0008
          0.85 5876  6 .9699 .0044 <- 0.95 27999 3 .8922 .0326  1.00 53487  1 .8628 .0748
  loop    0.65  485  2 .9966 .0004   0.70  576  2 .9964 .0006   0.75   739  2 .9960 .0008
          0.85 1209  1 .9945 .0017   0.95 2590  1 .9899 .0034   1.00 13468  1 .9552 .0140 <-

Every slot has an admissible threshold. None fails.

WHY THIS IS NOT FROZEN. "Select the finest admissible tau" was written when sparsity was
expected to be the binding constraint. Under coverage the binding constraint moved and
nothing now pushes back against selecting the finest available threshold, so three slots
select tau = 1.00, which is exact sequence identity and no clustering at all. Against the
Das genomic loci counts, CP lands at 3,113 types versus 29 loci, LRR1 at 6,585 versus 66,
the loop at 13,468 versus 91, LRRv at 5,876 versus 601. proposal.tex expects the rule to
"land near the germline scale of several hundred types, which is the biologically natural
granularity". These are ten to one hundred times above it.

The cause is the same heavy tail seen from the other side. Coverage counts token MASS,
and public clones are common enough that 96% of LRR1 mass sits in types holding 50 or
more copies even at exact identity, while the median type holds 2. The criterion is
satisfied while most TYPES stay unlearnable. The registered median tracked the tail and
was too strict; coverage cannot see the tail and is too lax.

Under consideration, decision pending, nothing frozen:
  1. Freeze as agreed and accept tau = 1.00 for three slots.
  2. Add a per-slot type ceiling derived from the Das locus counts, which are external and
     were registered, rather than from the table above.
  3. Select the COARSEST admissible threshold rather than the finest, on the grounds that
     the failure mode inverted. Changes one word, adds no constant, and selects 495, 503,
     294, 57, 270 and 485 types, which is the germline scale the proposal expected. LRR1
     would then correctly fail its 100-type floor at 57.

No endpoint has been computed under any of them.

## What the clustering actually is, for the methods section

IMPLEMENTATION. Ours, vlrtools/build_vocab.py cluster(). Neither MMseqs2 nor CD-HIT is
installed on this machine or invoked anywhere in the pipeline. The algorithm is greedy
incremental clustering, the same algorithm CD-HIT implements: walk unique sequences in a
fixed order, join the FIRST representative within the threshold, otherwise open a new
cluster. Not single-linkage; membership is defined against the representative only and is
never transitive. Say "greedy incremental clustering, our implementation, equivalent in
algorithm to CD-HIT". Do not say the vocabulary was clustered with CD-HIT or MMseqs2.

TAU IS TRUE UNGAPPED PERCENT IDENTITY, NOT A PROXY. The test is
    (buf[L][row] == vec).sum() >= threshold * L
counting positions carrying the same residue. The k-mer index is only a prefilter
choosing which representatives to compare; every surviving candidate is then checked by
that exact test, so no pair is joined on k-mer evidence. The comparisons against Zia's
cluster counts at matching thresholds are therefore valid.

NO ALIGNER, BECAUSE NO ALIGNMENT. Only equal-length sequences are compared; different
lengths occupy different buckets and can never join. Identity is normalised by the shared
length, so the shorter-or-longer question does not arise. Exact for the five slots whose
length the paper's filters fix. A real deviation for LRR-CT and the loop, where a
one-residue length difference forces two clusters an aligner would merge.

THAT DEVIATION BIASES THE RESULT UPWARD, NOT NEUTRALLY. An earlier version of this file
said the splitting "cannot inflate the dependence". That was wrong and is corrected here.
Splitting a vocabulary is a refinement: the coarse label is a deterministic function of
the fine one, so by the data processing inequality the mutual information under the finer
vocabulary is greater than or equal to that under the coarser. Refinement can raise
measured dependence and can never lower it. Finite-sample MI bias also grows with the
number of types, in the same direction. This is the same argument used to reject the
finest-admissible rule, where near-unique types inflate apparent dependence because a
type approaches an identifier for an individual sequence; the equal-length restriction
does a weaker version of it to LRR-CT and the loop, which is why they carry 846 and 739
types while the fixed-length slots do not behave that way. The bias is quantified below
rather than left acknowledged.

ORDER-DEPENDENT BUT DETERMINISTIC, AND SEEDLESS. Order is
    uniq = sorted(set(seqs), key=lambda s: (-len(s), s))
deduplicate, then descending length, then lexical. Independent of file order, of
occurrence counts, and of any RNG. Two runs give byte-identical output. Reproducibility
needs no seed because there is no randomness to seed. CD-HIT also sorts by length, but
breaks ties by input order rather than lexically.

THE PREFILTER CHANGED NO ASSIGNMENT. Verified by running the pre-vectorisation scan and
the current implementation over the same real modules and comparing full assignment
dictionaries, not cluster counts:
    LRRv   tau 0.75  14,168 unique  337 clusters both  identical
    LRR1   tau 0.70   2,890 unique   86 clusters both  identical
    CP     tau 0.70   1,146 unique  207 clusters both  identical
    LRR-CT tau 0.75   9,936 unique  335 clusters both  identical
It cannot differ: two sequences of length L within tau differ in at most
m = floor(L(1-tau)) positions, each mismatch destroys at most k of the L-k+1 overlapping
k-mers, so a true match shares at least (L-k+1) - m*k. The filter skips only
representatives below that bound. Candidates are walked in cluster-creation order, so
first-match-wins picks the same representative as an unfiltered scan. The candidate table
and the frozen vocabulary share identical clustering semantics; only runtime changed.

TWO THINGS ABOUT THE ZIA COMPARISON THAT MUST BE READ TOGETHER. Tau means the same
quantity in both: percent amino-acid identity. So the THRESHOLDS are comparable and a
statement about our vocabulary at tau 0.75 is about the same notion of similarity as
theirs at 0.75. The COUNTS are not expected to match, for two reasons: they used CD-HIT
v4.8.1 at default parameters and we use our own greedy implementation, and our
equal-length restriction splits clusters an aligner would merge. Comparable thresholds,
non-comparable counts.

The germline ratio check is unaffected by all of this, since it compares our counts
against Das's genomic locus counts rather than against Zia's cluster counts.

## Compute budget, reconciled 2026-12-26 against the authenticated account

Account ID redacted, read from Cost Explorer rather than from a screenshot or memory.

  credits consumed   $16.765 total   ($16.7580 November, $0.0072 December, $0 Jul-Oct)
  credits available  $273.25
  running instances  none

An earlier plan in this session worked from $150, which was wrong by $123. Use $273.25.

THE EXPIRY IS UNVERIFIED AND MUST NOT BE ASSERTED. Credit expiration dates are not
exposed by Cost Explorer or any CLI surface; they appear only on the Billing console
credits page. A date of 2027-02-28 has been mentioned in this session and has NOT been
confirmed against the console. Do not carry it into any plan or document as fact.

The expiry is the binding constraint on the generative half, not the balance. The
generator is budgeted at roughly 15 GPU-hours, about $15 to $20 on a g5.xlarge, which
fits comfortably inside either figure. December's credit draw of under one cent confirms
nothing is running against the balance while this work sits.
