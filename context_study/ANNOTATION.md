# Sensitivity to agreement on module boundaries

We used the original held-out predictions to answer one narrower question. If we restrict scoring to rows for which a second annotator supports the original variable boundaries, does the context comparison change?

## Procedure

The [analysis](pfam_check.py) reconstructed the 72,666 held-out rows with at least three variable modules from SRR29656293. These rows include the shared-row sensitivity population. Each fold's target arrays, predictions, input and vocabulary hashes were checked against the original study. The read-to-row map follows the corpus layout order and checks the original variable IDs and counts.

The second pass used [Pfam PF00560.41 (LRR_1)](https://www.ebi.ac.uk/interpro/entry/pfam/PF00560/) with HMMER, domain and sequence E thresholds of 1, the original tolerance of two residues on hit spacing and the existing hit classification rules. Searches used randomized blocks with a fixed sequence database size of 3,334 to approximate the original Gate 2 setting. The observed modal raw start difference was +4, matching the historical gate. This offset includes the difference between one-based Pfam starts and zero-based motif starts. We applied the historical +4 offset throughout. The [results](local/pfam.json) include the profile checksum and individual fold and seed scores.

The generic profile cannot reliably anchor the final repeat against the short CP. We compared the number and ordered starts of the first k−1 primary repeats to all hits classified as LRRv. In the count and boundary subsets, predictions for the original terminal repeat remain in the score. An additional internal-only check requires a near match at the target and both immediately preceding starts without requiring agreement everywhere else.

## Results

Positive differences mean the added context helped. Each animal has equal weight after averaging the three paired seeds. The counts refer to predictions at position three or later, from complete rows absent from training.

| Scoring population | Targets | T0 minus T1 | T1 minus Tfull | Animals favoring Tfull over T1 |
|---|---:|---:|---:|---:|
| Primary private population | 81,588 | 0.67803 | −0.00669 | 2/6 |
| Same nonterminal count | 13,837 | 0.55502 | +0.00492 | 4/6 |
| Count and all starts within one residue | 8,413 | 0.60422 | +0.00805 | 5/6 |
| Count and all starts exact | 5,069 | 0.44664 | +0.00225 | 5/6 |
| All internal targets | 23,438 | 0.94097 | −0.01586 | 1/6 |
| Internal target and two prior starts supported | 3,281 | 1.08502 | +0.00058 | 1/6 |

The nearest-module gain was positive in all animals in all six analyses. The longer-history contrast changes sign across subsets. It remains below 0.01450 bits in each aggregate. That threshold was set for the primary analysis. Its use here is descriptive. Filtering is strongly selective and can change case mix. These checks do not establish equivalence, the true boundaries, or performance of a separately tokenized model retrained on Pfam labels.

## Where does the reversal occur?

The profile checks nonterminal starts. The [position split](annotation_position.py) distinguishes predictions with their own start checked from predictions for the final repeat. This is exploratory. We confirmed the combined results against every original fold and seed before splitting.

| Agreement rule | Predicted position | Targets | T0 minus T1 | T1 minus Tfull | Animals favoring Tfull over T1 |
|---|---|---:|---:|---:|---:|
| None | Final | 58,150 | 0.56674 | −0.00282 | 4/6 |
| None | Internal | 23,438 | 0.94097 | −0.01586 | 1/6 |
| Within one residue | Final | 6,767 | 0.49279 | +0.00878 | 5/6 |
| Within one residue | Internal | 1,646 | 1.03322 | +0.00080 | 2/6 |
| Exact | Final | 4,313 | 0.38787 | +0.00582 | 5/6 |
| Exact | Internal | 756 | 0.78028 | −0.02024 | 1/6 |

The small advantage for older context is concentrated in final predictions, which comprise 80.4% of the near-agreement group. For these predictions the procedure checks the earlier modules but cannot confirm the target start. The immediate predecessor helps in all six animals in each row. For internal predictions, the sign of the longer-history mean depends on the tolerance, and most animals favor the shorter history under either rule. Interpret the exact internal estimate cautiously given its 76 to 228 targets per animal. The separate three-start check in the first table allows disagreement at other positions. Animal-level averaging means a pooled target-weighted average of the two position means need not equal the overall mean. [Per-animal and seed breakdown](local/pfam_position.json).

## Does the changed mix of rows explain the shift?

Close agreement selected 6,767 of 58,150 private rows, yielding 8,413 of 81,588 targets. Averaging within each animal and then across animals, 75.0% of these inputs had been seen in training, compared with 62.6% in the remaining group. A full row can be new while its prefix has been seen.

The [post hoc comparison](annotation_mix.py) grouped predictions by animal, number of variable modules, target position, LRR-NT presence and whether the complete input appeared in training. Within each animal we kept strata represented in both groups. We averaged each group's history gain with the same weights, proportional to the number of agreement targets in that stratum. This retained every agreement target. We then averaged the six animal estimates equally.

| Boundary criterion | Agreement targets | Other targets in overlapping strata | Agreement gain | Reweighted other gain | Difference | Animals with positive difference |
|---|---:|---:|---:|---:|---:|---:|
| Within one residue | 8,413 | 71,763 | +0.00805 | −0.00555 | +0.01360 | 6/6 |
| Exact | 5,069 | 73,919 | +0.00225 | −0.00363 | +0.00588 | 5/6 |

All effects are bits per target. The last two columns compare the *change* in the benefit of older context between groups. On the near-agreement subset itself, full history improved the score in five animals. These measured composition differences do not fully explain the shift. The two groups can still differ in module identity, frequency and other properties that affect both profile detection and predictability. Agreement is a property of the observed molecule and can depend on the outcome. It cannot be assumed to show annotation accuracy or define a deployable prediction rule. [Per-animal values](local/pfam_mix.json).

The near-agreement mean was positive for each of the three training seeds (+0.00501, +0.01403, +0.00510) and for every five-animal average (+0.00451 to +0.01492). Under exact agreement the five-animal averages ranged from −0.00127 to +0.01365. The subsets are nested and were examined after the primary analysis.

## Reproduction

Use the verified original fits under `original/study-<fold>-<seed>` and the original inputs under `work/vocab6`. Place the gzipped reads at `reads.fastq.gz` and the single uncompressed PF00560.41 profile at `PF00560.hmm`. With HMMER on PATH, run from the project root in a fresh working copy.

~~~sh
python -m context_study.annotation_mix
cp out/pfam.json context_study/local/pfam.json
python -m context_study.annotation_position original out/membership.npz
~~~

The first command writes the profile summary, standardized comparison and membership flags together. The position split also reads the original count tables in `work/context_v1/counts`.
