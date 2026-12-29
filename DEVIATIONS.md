# Deviations from the registered protocol

Written 2026-12-26, before the generative model was built and before any endpoint was
reported outside this repository. Every number here was produced by code in this folder
on the full public library, SRA run SRR29656293.

One deviation is recorded: the vocabulary selection rule was amended. This section gives
the registered rule, the measurement showing it cannot fire, the ground for amending it,
the amended rule, what was known when, and the sensitivity analysis that shows the
amendment does not reach the result.

---

## 1. The rule as registered

From the vocabulary section of `proposal.tex`, fixed before any sequence was read:

> We select the finest threshold, meaning the largest τ, satisfying OOV(τ) ≤ 0.05 and
> m(τ) ≥ 50. Both constants are fixed now. If no candidate threshold satisfies both, or
> if |V(τ)| at the selected threshold falls below 100 types, we report the primary
> endpoint as uninformative and do not report equivalence, since a vocabulary that coarse
> cannot carry the dependence the endpoint is defined over.

Here m(τ) is the median tokens per type on the training animals and OOV(τ) is the share
of validation module tokens with no type at the chosen threshold. The candidate
thresholds are the six the source paper reports: 0.65, 0.70, 0.75, 0.85, 0.95, 1.00.

## 2. The registered rule cannot fire on this data

Measured on all 5,975,720 scorable modules, four training animals, with the test donor
and the validation animal both excluded. No slot type satisfies m(τ) ≥ 50 at any
threshold. The best value reached anywhere is 46, on LRR1 at τ = 0.70.

    best median tokens per type, by slot
      LRR1    46 at τ 0.70        LRRv     8 at τ 0.75
      CP       3 at τ 0.65        LRR-NT   2 at τ 0.65
      LRR-CT   2 at τ 0.65        loop     2 at τ 0.65

OOV is not the binding constraint. It ranges from 0.0001 to 0.07 against a ceiling of
0.05 and is satisfied at almost every candidate.

More data does not fix this. The vocabulary is singleton-heavy, and new rare types arrive
about as fast as counts accumulate on common ones, so the median does not climb with
corpus size. The median at 2,991 molecules, 242,142 molecules and 974,254 molecules is
substantially the same.

For LRR1 the two clauses close on each other. At τ = 0.70 it has 109 types and a median
of 46, four short of the floor. At τ = 0.65, the only coarser candidate, the median falls
to 34 and the vocabulary drops to 57 types, below the registered 100-type floor. There is
no admissible threshold for that slot under the registered rule.

## 3. Why this is grounds for amendment rather than for overriding

The registered guard states its own purpose: a vocabulary too coarse "cannot carry the
dependence the endpoint is defined over". It is aimed at a vocabulary coarsened until its
types stop meaning anything.

What triggered it is the opposite condition. At τ = 0.85 LRRv carries 5,876 types of
which about a fifth are singletons. The median is held down by a tail of rare types, not
by types having been merged into meaninglessness. The vocabulary is too fine.

So the guard fires for a case the proposal did not contemplate, and the reason the
proposal gives for the guard does not describe the situation that set it off.

## 4. The first amendment form, which was never frozen

Replacing the median with coverage, defined as the fraction of training token mass in
types holding at least 50 tokens, with the threshold at 0.95. The 0.95 comes from the
registered OOV tolerance in `proposal.tex`: 0.05 was fixed before any data existed as the
tolerable share of token mass the model cannot use, and training mass sitting in types
too rare to learn from is the same failure class seen from the other side.

This was not frozen and no endpoint was computed under it. It admits all six slot types,
but it interacts badly with the registered instruction to select the finest τ. Token mass
concentrates in public clones and stays above 0.95 at nearly every granularity, so
"finest admissible" selects τ = 1.00 for CP, LRR1 and the loop. That is exact sequence
identity and no clustering at all, at 3,113, 6,585 and 13,468 types against germline
counts of 29, 66 and 91.

The registered median was doing two jobs, checking that types are sufficiently attested
and braking the direction of selection. Coverage does the first and cannot do the second.

## 5. The frozen rule

Frozen 2026-12-26, before any endpoint was computed under it.

> Select the τ maximising the median tokens per type, subject to OOV(τ) ≤ 0.05,
> coverage(τ) ≥ 0.95, and |V(τ)| ≥ 100, with ties broken toward the finer threshold.

No constant is introduced. The 50 survives as the attestation level inside coverage. The
0.05 survives as the tolerance. The 0.95 is 1 − 0.05. The 100-type floor is unchanged.
Only the statistic changes, and the statistic is what the measurement in section 2 shows
to be mis-specified: the median works as a quantity to maximise and does not work as a
bar, because on this data it can never clear one.

**This form was identified after the candidate table in section 7 had been computed.** It
was not pre-registered. The table was computed on training animals only and no test donor
influenced it, but the sequence was: compute the table, observe the registered rule could
not fire, then choose this form. That is stated here rather than left to be inferred.

**The frozen rule admits all six slot types.** So do both alternatives considered. An
earlier draft of this record claimed the coarsest-admissible alternative would fail LRR1;
that was wrong. LRR1 at τ = 0.65 has 57 types and is inadmissible under the 100-type
floor, so coarsest-admissible selects τ = 0.70 at 109 types, the same as the frozen rule.
No candidate rule fails any slot.

## 6. What the frozen rule selects

    slot     τ     types   median
    CP      0.70     495        3
    LRR-CT  0.75     846        2
    LRR-NT  0.75     586        2
    LRR1    0.70     109       46
    LRRv    0.75     758        8
    loop    0.75     739        2

## 7. The full candidate table

Every slot at every candidate threshold, as the registered protocol requires. Training
animals only. Columns are threshold, vocabulary size, median tokens per type, coverage,
OOV.

    slot       tau   types  median  coverage      OOV  selected by
    CP        0.65     495       3    0.9964   0.0005  coarsest
    CP        0.70     495       3    0.9964   0.0005  FROZEN
    CP        0.75     848       2    0.9942   0.0008
    CP        0.85    1683       2    0.9897   0.0017
    CP        0.95    3113       1    0.9839   0.0055
    CP        1.00    3113       1    0.9839   0.0055  finest

    LRR-CT    0.65     503       2    0.9971   0.0004  coarsest
    LRR-CT    0.70     638       2    0.9963   0.0006
    LRR-CT    0.75     846       2    0.9953   0.0008  FROZEN
    LRR-CT    0.85    1712       1    0.9916   0.0021
    LRR-CT    0.95    6908       1    0.9685   0.0091  finest
    LRR-CT    1.00   38081       1    0.8775   0.0626

    LRR-NT    0.65     294       2    0.9844   0.0022  coarsest
    LRR-NT    0.70     372       2    0.9814   0.0024
    LRR-NT    0.75     586       2    0.9741   0.0050  FROZEN, finest
    LRR-NT    0.85    1180       1    0.9482   0.0118
    LRR-NT    0.95    3557       1    0.8513   0.0690
    LRR-NT    1.00    5209       1    0.8319   0.1172

    LRR1      0.65      57      34    0.9994   0.0000
    LRR1      0.70     109      46    0.9989   0.0001  FROZEN, coarsest
    LRR1      0.75     224      24    0.9979   0.0002
    LRR1      0.85    1284       6    0.9872   0.0015
    LRR1      0.95    6585       2    0.9609   0.0213
    LRR1      1.00    6585       2    0.9609   0.0213  finest

    LRRv      0.65     270       7    0.9991   0.0001  coarsest
    LRRv      0.70     455       7    0.9983   0.0001
    LRRv      0.75     758       8    0.9971   0.0008  FROZEN
    LRRv      0.85    5876       6    0.9699   0.0044  finest
    LRRv      0.95   27999       3    0.8922   0.0326
    LRRv      1.00   53487       1    0.8628   0.0748

    loop      0.65     485       2    0.9966   0.0004  coarsest
    loop      0.70     576       2    0.9964   0.0006
    loop      0.75     739       2    0.9960   0.0008  FROZEN
    loop      0.85    1209       1    0.9945   0.0017
    loop      0.95    2590       1    0.9899   0.0034
    loop      1.00   13468       1    0.9552   0.0140  finest

The registered rule selects nothing in any row, which is the content of section 2.

## 8. An independent check on the output, from registered external data

This is not the selection rule and the rule is not written in terms of it. Writing it in
terms of this ratio would require a multiplier, and a multiplier chosen now would be a
fitted parameter.

Das et al.'s genomic locus counts were cited in `proposal.tex` before any sequence was
read: CP 29, LRR-NT 79, LRR1 66, LRRv 601, LRR-CT 91, loop 91. A module vocabulary should
sit above its own germline count. Somatic assembly adds variation and cannot remove
germline modules, so a vocabulary below germline has merged distinct germline donors into
one type and destroyed the combinatorial unit the endpoint is defined over. A vocabulary
far above germline has split one germline module into many types, so a model fitted to it
learns sequence variation rather than module choice.

    slot     loci    frozen    coarsest    finest
    LRRv      601     1.26x       0.45x     9.78x
    LRR1       66     1.65x       1.65x    99.77x
    CP         29    17.07x      17.07x   107.34x
    LRR-CT     91     9.30x       5.53x    75.91x
    LRR-NT     79     7.42x       3.72x     7.42x
    loop       91     8.12x       5.33x   148.00x

LRRv and LRR1 carry the diversity. Under the frozen rule they land at 1.26× and 1.65×,
which is what one type per germline module plus modest somatic variation predicts. Under
finest-admissible they are 9.78× and 99.77×. Under coarsest-admissible LRRv falls to
0.45×, below germline, merging distinct donors.

## 9. A caveat on the four non-core slots

CP, LRR-CT, LRR-NT and the loop land at 7× to 17× germline under the frozen rule, higher
than one type per germline module predicts. The likely account is junctional variation at
those boundaries, since these are the capping and connecting modules rather than the
variable core. This is an account and not a result. It has not been tested, and the rule
was not changed to accommodate it.

## 10. Sensitivity: the endpoint under all three candidate rules

Computed after the criterion was frozen, on the full library, test donor excluded
throughout. H₀ is measured per arm from that arm's own token table, so the margin differs
between arms by construction.

    rule             gate    bound   95% low   margin   inherited   × margin
    frozen           open    9.206     9.180    0.558       0.101      16.5×
    coarsest         open    6.855     6.836    0.500       0.058      13.7×
    finest           open   22.033    21.975    0.974       0.575      22.6×

The gate opens under every rule, so the choice of selection criterion does not reach the
conclusion.

Read the finest arm with its caveat, which was stated before the number was computed. At
τ = 1.00 the median type holds one or two tokens, so types approach being identifiers for
individual sequences, and part of what is measured there is clone identity rather than
structure between module types. Its inherited component is 0.575 bits against 0.101 for
the frozen rule, 5.7× larger: when types are nearly unique sequences, co-occurrence
begins to track which animal a molecule came from. The number behaves as the caveat
predicted.

Under the frozen rule the inherited component is 0.101 bits, 1.1% of the bound. The
within-animal shuffle leaves an animal's inherited cassettes intact and destroys only
which modules travel together, so that is the share of the dependence attributable to
genome composition rather than to assembly.

## 11. Superseded numbers

An earlier run used a vocabulary forced to τ = 0.70 with the selection rule bypassed, and
reported a bound of 7.88 bits against a margin of 0.50. It was labelled provisional when
computed. It is superseded by the 9.206 figure in section 10 and should not be quoted. No
number computed before the freeze appears in any reported result.

---

## 12. The equal-length restriction, and the bias it contributes

The frozen clustering compares only equal-length sequences, so LRR-CT and the loop are
split wherever two sequences differ in length by even one residue. An aligner would merge
some of those.

**The direction of that bias is upward, and an earlier version of this record had it
backwards.** Splitting a vocabulary is a refinement: the coarse label is a deterministic
function of the fine one, so by the data processing inequality the mutual information
under the finer vocabulary is greater than or equal to that under the coarser one.
Refinement can raise measured dependence and cannot lower it. Finite-sample MI bias also
grows with type count, in the same direction. This is the same argument used in section 10
to discount the finest-admissible arm.

### How it was measured, and a failed first attempt

The first attempt recomputed the two slots from scratch using a length-tolerant identity.
That was invalid as a bias check. Allowing a sequence to join a different-length
representative changes which representative claims it, the greedy walk cascades, and the
result is a DIFFERENT partition rather than a coarsening of the frozen one. The data
processing inequality applies only to nested partitions. The giveaway was that LRR-CT came
back with fewer types but HIGHER entropy, 817 types at 3.860 bits against 847 at 3.467,
which merging cannot produce. That arm reported a bound of 9.771, above the frozen 9.206,
and it measures nothing about splitting. It is recorded here because the failure mode is
easy to repeat.

The valid check starts from the frozen assignment and merges frozen clusters whose
representatives agree, compared from the N-terminus with identity normalised by the longer
representative. Every frozen cluster maps into exactly one merged cluster, so the merged
labelling is a deterministic function of the frozen one and the coarsening is strict.
Verified: entropy falls in both merged slots and is unchanged in the other four.

    slot      frozen types / entropy     merged types / entropy
    LRR-CT         847 / 3.467                791 / 3.463
    loop           740 / 3.293                653 / 3.290
    CP, LRR-NT, LRR1, LRRv: unchanged, as intended

### Result

    arm                          gate    bound   margin   inherited   × margin
    frozen (equal-length)        open    9.206    0.558       0.101      16.5×
    merged, strict coarsening    open    9.204    0.557       0.101      16.5×

    bias attributable to equal-length splitting: +0.0026 bits, 0.03% of the bound

The inflation is three hundredths of one percent of the frozen bound, against a result
that clears its margin by 16.5×. The bias is in the favourable direction, as the theory
says it must be, and it is negligible in size.

This is a LOWER bound on the splitting bias, not an exact correction. The merge is
ungapped and does not shift sequences against each other, so it recovers terminal length
differences and not internal indels. A full alignment-based merge would recover at least
as much and the measured bias could only grow from 0.03%, which does not approach the
margin.

The frozen 9.206 figure stands as the headline and is not revised.

---

## 13. The order average is capped at 5,040 orderings

The symmetrised likelihood averages over every ordering of the k variable (LRRv) slots.
`model.py` asserted that "with k at two or three the sum has at most six terms". That is
false on the real corpus. Measured here on `work/tok.real.dd.nosub.tsv`, 181,589 items:

    k      items        k!            k      items        k!
    1     43,477         1            6        637       720
    2     67,831         2            7         90     5,040
    3     50,284         6            8          8    40,320
    4     15,879        24            9          4   362,880
    5      3,378       120           10          1 3,628,800

    forward passes per evaluation pass, uncapped: 7,582,419

The worst single item needs 3,628,800 forward passes. The real-data run that followed
burned three hours, produced zero result cells, and was killed by its own timeout at
exit 124. The synthetic control, whose worst item is k=9 and which needs 1,545,072
passes, had completed.

### What changed

Enumeration is capped at 5,040 orderings, which is exactly 7!. For k ≤ 7 the average is
still exact. For k ≥ 8, 5,040 orderings are sampled uniformly without replacement and the
estimate becomes

    logsumexp(sampled orderings) − log 5,040

**This is a downward-biased estimator of the true log-mean, not an exact value.** The
sample mean of the likelihood is unbiased for the true mean, and log is concave, so by
Jensen's inequality the expectation of the logarithm sits at or below the logarithm of
the true mean. The bias is therefore downward *in expectation*; a single draw can land on
either side. Measured on an untrained toy model over 40 k=5 sequences, sampling 24 of 120
orderings gave a mean gap of −0.0851 bits with 75% of draws below the exact value, and
sampling 90 of 120 gave a mean gap of −0.0056 bits. The direction of the bias is as the
inequality predicts; the per-draw sign is not guaranteed.

**Scope.** On the real corpus this affects 13 items of 181,589, those with k ≥ 8. The
other 181,576 are averaged exactly as before. On the positive-control ladder
(`tok.pos0.*`) it affects 3 items of 119,890.

**Both arms are treated identically.** The generator is seeded on k alone, so for a given
layout the real arm and the shuffled arm draw the same 5,040 orderings. The endpoint is a
difference between the two, so a bias entering both sides alike does not move it. This is
verified by a test asserting the two calls return identical ordering sets.

Measured effect on cost, per evaluation pass:

    corpus                      uncapped      capped   reduction
    tok.real.dd.nosub.tsv      7,582,419   2,245,059        3.4×
    tok.pos0.22.tsv            1,902,377   1,151,417        1.7×

The reduction is modest in aggregate because most items are small; what it removes is the
single 3.6-million-pass item that made the run unbounded in practice. The cost is no
longer dominated by a handful of items.

Results already in this repository were computed by full enumeration, including for their
k=8 and k=9 items, because the cap did not exist. Rerunning any of them now would take the
sampled path for those few items and could move the reported value slightly. The earlier
numbers are not restated as equal to what the capped code would produce; they are prior
measurements under the uncapped estimator, and that is how they should be read.

## 14. The baseline smoothing constant was fixed, and 72% of the margin was the handicap

The first-order count baseline smooths with `(count + alpha) / (context_total + alpha * v)`,
where `v` is the slot's full training support widened by one. For LRRv that support runs to
hundreds of types, so for a bigram context observed twenty times the denominator is dominated
by smoothing mass rather than by evidence. `alpha` was fixed at 1.0 and never fitted.

Sweeping it showed the comparator was crippled, not merely imprecise. The margin the
transformer holds over it was reported as +1.554 bits per molecule; against a baseline whose
`alpha` is chosen properly the margin is **+0.442** (SD 0.260, SE 0.106, t = 4.2 on 5 df,
positive in 6 of 6 folds). Seventy-two per cent of the original figure was the baseline being
handicapped.

`alpha` is now chosen per outer fold by leave-one-animal-out over that fold's five training
animals: each is scored in turn by a model fitted to the other four, the curve is averaged,
and the argmin taken. The held-out animal never influences the choice. Each arm is tuned at
its own argmin over the grid 1, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 0.0003. The first-order
arm selects 0.03 on five folds and 0.1 on one, interior to the grid. The independent arm
selects the grid maximum; extending to 3, 10 and 30 on one fold moves it by at most 0.004
bits, so that arm is insensitive and its +4.243 margin does not change.

The second-order arm is worse than the first in 6 of 6 folds at every smoothing strength
tried, so the margin was never a context-length effect.

**Scope.** Only the comparison against the count baselines carries `alpha`. The model-free
0.6244 bits, the 81% out-of-sample recovery, the cassette control, the stop-carrying arm and
the decay with separation involve no fitted smoothing and do not move.

## 15. A flat curve that was never real

While checking whether the independent arm's selected `alpha` sat at a grid boundary, four
runs at alpha = 1, 3, 10 and 30 were launched to separate files and then read back in a loop
whose path was built inside a single-quoted Python string. The shell expanded the loop
variable before Python saw it, so all four reads opened the last file written. The four
identical numbers that came back read as a perfectly flat curve, which is exactly what the
hypothesis under test predicted.

Rerun with the paths built correctly, the curve is not flat: 25.5797, 25.5785, 25.5755,
25.5687, 25.5648, 25.6125, 25.8612 bits across alpha from 0.03 to 30, with a shallow optimum
near 3.0. The conclusion happened to survive, because the arm really is insensitive and the
optimum really is worth only 0.004 bits. The conclusion was not what the broken read had
established.

Recorded because a false flat line is the failure shape least likely to be challenged: it
agrees with the expectation, it has no outlier to investigate, and nothing about it looks
like an error.
