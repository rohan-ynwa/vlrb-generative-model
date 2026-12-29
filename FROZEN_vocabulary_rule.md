# Amended vocabulary selection criterion

Status: FROZEN on 2026-12-26, before any endpoint was computed under it.

## The rule

Select the threshold tau maximising the median tokens per type, subject to

    OOV(tau)      <= 0.05
    coverage(tau) >= 0.95
    |V(tau)|      >= 100

with ties broken toward the finer threshold. Applied per slot type. Coverage is the
fraction of training token mass in types holding at least 50 tokens.

## What changed, and what did not

The registered rule selected the FINEST tau satisfying OOV <= 0.05 and median >= 50.

No constant changes. The 50 survives as the attestation level inside coverage. The 0.05
survives as the tolerance. The 0.95 is 1 - 0.05, taken from the registered OOV tolerance
in proposal.tex and not from any measured value. The 100-type floor is unchanged.

Only the statistic changes, and the statistic is the thing shown to be mis-specified.

## Why

The registered median >= 50 was doing two jobs: checking types are sufficiently
attested, and braking the "select the finest tau" direction. On this data it can do
neither. It never reaches 50 at any threshold for any slot, peaking at 46 on LRR1, so as
a bar it fires always. It is also not monotonic in tau, so coarsening does not reliably
lift it.

Replacing it with coverage did the first job and could not do the second: token mass
concentrates in public clones and stays above 0.95 at nearly every granularity, so
"finest admissible" ran to tau = 1.00, meaning exact sequence identity and no clustering,
at ten to one hundred times the germline scale proposal.tex expects.

Keeping the median as the quantity MAXIMISED, rather than as a bar it can never clear,
restores the brake using a statistic that was already registered.

## The independent check the rule's output is judged against

THIS IS NOT THE SELECTION RULE. It is a separate check on what the rule produced,
computed from data registered in proposal.tex before any sequence was read: the Das
genomic locus counts, CP 29, LRR-NT 79, LRR1 66, LRRv 601, LRR-CT 91, loop 91. The rule
is not written in terms of this ratio, because that would need a multiplier and a
multiplier chosen now would be a fitted parameter.

A module vocabulary should sit above its own germline count. Somatic assembly adds
variation and cannot remove germline modules, so a vocabulary BELOW germline has merged
distinct germline donors into one type and destroyed the combinatorial unit the endpoint
is defined over. A vocabulary far ABOVE germline has split one germline module into many
types, so the model learns sequence variation rather than module choice.

Measured, vocabulary size over germline loci:

    slot     loci    argmax-median   coarsest    finest
    LRRv      601        1.26x         0.45x      9.78x
    LRR1       66        1.65x         1.65x     99.77x
    CP         29       17.07x        17.07x    107.34x
    LRR-CT     91        9.30x         5.53x     75.91x
    LRR-NT     79        7.42x         3.72x      7.42x
    loop       91        8.12x         5.33x    148.00x

LRRv and LRR1 carry the diversity, at 601 and 66 loci. Under the frozen rule they land
at 1.26x and 1.65x, which is what one type per germline module plus modest somatic
variation predicts. Under finest admissible they are 9.78x and 99.77x. Under coarsest
admissible LRRv falls to 0.45x, below germline, merging distinct donors.

CORRECTION to an earlier statement. Coarsest admissible does NOT put LRR1 below germline
and does NOT fail it. LRR1 at tau 0.65 has 57 types and is inadmissible under the
100-type floor, so coarsest selects tau 0.70 at 109 types, 1.65x, identical to the frozen
rule. The below-germline failure is LRRv alone. Both the earlier "coarsest fails LRR1"
and the predicted 0.9x for LRR1 were wrong, and are corrected here from the measured
table.

HONEST CAVEAT. CP, LRR-CT, LRR-NT and the loop land at 7x to 17x under the frozen rule,
higher than one type per germline module predicts. The likely account is junctional
variation at those slot boundaries, since these are the capping and connecting modules
rather than the variable core. That is an account and not a result, it has not been
tested, and the rule is not changed to accommodate it.

## Mandatory disclosures

1. This form was identified AFTER the candidate table had been computed. It was not
   pre-registered. The table it was chosen against used training animals only.
2. It admits all six slot types. So do both sensitivity arms. An earlier statement that
   the coarsest-admissible arm would fail LRR1 is WRONG and is corrected here: LRR1 at
   tau 0.65 has 57 types and is inadmissible under the 100-type floor, so coarsest
   selects tau 0.70 at 109 types. No arm fails any slot.
6. The justification for this form rests on the germline locus ratio above, which was
   registered before any data existed, NOT on where the median happens to peak in the
   candidate table. The table was computed before the rule was chosen, so "the median
   peaks here" cannot carry the argument and is not used as its ground.
3. The registered rule remains the PRIMARY analysis and its failure is reported in full.
   This criterion is a labelled secondary.
4. The full candidate table for every slot at every threshold is published, with types,
   median, coverage and OOV, as proposal.tex already requires.
5. The endpoint is computed under this rule and under both alternatives, and all three
   are reported together whatever they show.

## Selections, computed from the data rather than asserted

    slot     tau   types  median
    CP      0.70     495       3
    LRR-CT  0.75     846       2
    LRR-NT  0.75     586       2
    LRR1    0.70     109      46
    LRRv    0.75     758       8
    loop    0.75     739       2

These land at the germline scale proposal.tex anticipated, "several hundred types".

## Sensitivity arms

    coarsest admissible: CP 0.65/495, LRR-CT 0.65/503, LRR-NT 0.65/294,
                         LRR1 0.70/109, LRRv 0.65/270, loop 0.65/485
    finest admissible:   CP 1.00/3113, LRR-CT 0.95/6908, LRR-NT 0.75/586,
                         LRR1 1.00/6585, LRRv 0.85/5876, loop 1.00/13468

In the finest arm the median type holds one or two tokens, so types approach being
identifiers for individual sequences and a share of any dependence measured there is
clone identity rather than structure between module types. That caveat travels with the
number.

## Gate 3 under all three selection rules

Computed after the criterion was frozen, on the full library, holdout animal ATAGAT
excluded throughout. H_0 is measured per arm from that arm's own token table on training
animals, so the margin differs between arms by construction.

    rule             gate    bound   95% low   margin   inherited   x margin
    argmax-median    open    9.206     9.180    0.558       0.101      16.5x
    coarsest         open    6.855     6.836    0.500       0.058      13.7x
    finest           open   22.033    21.975    0.974       0.575      22.6x

THE GATE OPENS UNDER EVERY RULE. The choice of selection criterion does not change the
conclusion, so the objection that the criterion was amended after the candidate table was
computed does not reach the result. That is the point of running all three.

READ THE FINEST ARM WITH ITS CAVEAT. Its bound is 2.4 times the frozen arm's and its
inherited component is 5.7 times larger, 0.575 against 0.101. At tau = 1.00 the median
type holds one or two tokens, so types approach being identifiers for individual
sequences and a share of what is measured there is clone identity rather than structure
between module types. The jump in the inherited component is that effect showing up: when
types are nearly unique sequences, co-occurrence starts to track which animal a molecule
came from. The caveat was stated before the number was computed and the number is
consistent with it.

The inherited component under the frozen rule is 0.101 bits, 1.1% of the bound. The
within-animal shuffle preserves an animal's inherited cassettes and destroys only which
modules travel together, so this is the part of the dependence attributable to genome
composition rather than to assembly. Almost none of it is.

The provisional 7.88 figure from the forced tau 0.70 vocabulary is superseded and should
not be quoted anywhere.
