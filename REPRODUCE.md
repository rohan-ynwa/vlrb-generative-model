# Reproducing the VLRB context comparison

Run commands from the unpacked project root. Start with the offline check. It uses Python 3.9 or later and NumPy, makes no network requests and needs no accelerator. Training and rebuilding the corpora are separate tasks.

~~~sh
python -m context_study.replay
~~~

The last line should read **Score replay passed.** The script recomputes differences in held-out log loss. Within a model, positive gains favour the longer input. Between models, positive differences favour the restricted transformer (T1). It checks reported values to an absolute tolerance of 1e-10 bits. Targets within a fold receive equal weight. We pair seeds within a fold, then weight the six animals equally. The omit-one ranges describe the six five-animal means. Overlapping training sets limit their interpretation.

## Post hoc comparison across predictors

The replay prints all 18 fold and seed differences for each comparison. The count model uses a single deterministic fit per fold. The three transformer seeds describe fit variability within each fold. They do not give 18 independent animals. Both models know the upstream labels, repeat count and position. The transformer trains on every variable position. The count estimator fits positions two onward. The direction of any bias from that difference is unknown.

| Label rule | Targets | Cfull minus T1 (bits) | C1 minus T1 (bits) | Animals with lower T1 loss at every seed |
|---|---:|---:|---:|---:|
| Original | 81,588 | 0.213655 | 0.215004 | 6/6 |
| Common 75% | 85,976 | 0.237042 | 0.239017 | 6/6 |

Cfull can condition on the whole prefix before the target. T1 and C1 receive only the previous variable repeat alongside the fixed inputs. The headline contrasts T1 with Cfull. The primary comparison in the original protocol was T1 minus Tfull on private targets at position three or later. We added the count comparison after seeing the primary results. The clustering sensitivity reuses five folds and should be reported separately.

## Gains from earlier repeats within each predictor

| Private positions 3 and later | Targets | Previous repeat | Earlier repeats |
|---|---:|---:|---:|
| Transformer, original clustering | 81,588 | +0.678029 | −0.006695 |
| Counts, original clustering | 81,588 | +0.526908 | +0.001349 |
| Transformer, common 75% | 85,976 | +0.742693 | −0.000275 |
| Counts, common 75% | 85,976 | +0.571368 | +0.001975 |

Only the ATAGAT fold changed at 75%. The other five corpora and fits are reused. The ATAGAT intersection contains 8,889 private targets under both rules. The definitions of shared rows and familiar prefixes use different information. A shared row matches the whole string including the outcome. A familiar prefix matches only the visible input. The latter excludes the outcome.

## What is included

* **context_study/scores** contains seven compressed NumPy files, one per original fold and ATAGAT_75. Columns align across arrays for each file. The j and k arrays hold target position and repeat count. The public, seen and terminal flags identify a shared string, familiar prefix and final repeat. The matched flag marks the ATAGAT intersection within each vocabulary. Near and exact agreement flags apply to nonterminal boundaries in the original folds.
* T0, T1 and Tfull are bits per target in seed order 0, 1, 2. C0, C1, C2 and Cfull have one row each. The pre_one, pre_full, random_one and random_full arrays use seeds 41, 42, 43. No read identifiers, raw sequences, truth labels or checkpoints are in these arrays. The export code is in context_study/export_scores.py.
* **context_study/local** holds summary tables. The replay checks original, common-threshold, matched, prefix, boundary and ESM-2 comparisons. It takes the cluster assignments and group memberships as given. It cannot validate raw preprocessing, fit convergence, exact amino-acid matches or the relinking null from losses alone.
* **referee_audit** includes sparse-table controls, reference hashes, inner validation checks and the adjacent-table randomisation. Figure 5 uses stored randomisation summaries. To repeat the known-law calibration run `python -m referee_audit.calibration`. Repeating `python -m referee_audit.robustness` also requires the original global corpus at work/tok.real.dd.nosub.tsv and six fold corpora. The script runs a global sensitivity check before the fold tests, which fixes its random stream.
* **paper_workspace/context_figures.py** renders the five figures with NumPy and Matplotlib. Run `MPLBACKEND=Agg python paper_workspace/context_figures.py` in a fresh copy to regenerate PDFs and PNGs. The figures use fixed summaries, so check the scores separately.
* **tests** includes input visibility tests that change every forbidden identity individually and all together. With pytest and PyTorch installed run `python -m pytest -q tests`. ESM input tests additionally use transformers 4.46.3 and the local 8M checkpoint under work/esm_probe/model. The profile parser tests use small fixtures. Recreating the boundary analysis requires HMMER and the PF00560.41 profile.

## Synthetic controls

Run `python -m context_study.controls controls.json` and `python -m context_study.weak_control weak.json` with PyTorch for the binary examples in Appendix B. Reference summaries are under `context_study/local`.

## Rebuilding from the public reads

Use a fresh copy. The following steps create large intermediates. Obtain the original uncompressed FASTQ from SRA SRR29656293, retaining read names and order. Store it at work/SRR29656293.fastq. The analysis used the original motif calls, dropped the duplicated loop and collapsed duplicate label strings within animal. This study uses the revised argmax-median vocabulary rule. The historical default differs.

~~~sh
set -e
mkdir -p work/vocab6
python -m vlrtools.call_receptors --in work/SRR29656293.fastq --out work/calls.tsv --stats work/s1.json
python -m vlrtools.segment_motif --in work/calls.tsv --out work/mod_full.tsv --stats work/s2.json
gzip -c work/mod_full.tsv > work/mod_full.tsv.gz
for pair in ATAAAT-ATACAT ATACAT-ATAGAT ATAGAT-ATATAT ATATAT-ATTAAT ATTAAT-ATTTAT ATTTAT-ATAAAT
do
  f=${pair%-*}
  val=${pair#*-}
  python -m vlrtools.build_vocab --modules work/mod_full.tsv.gz --rule argmax-median \
    --holdout-animal "$f" --validation-animal "$val" --stats "work/vocab6/stats.$f.json" \
    --tokens-out "work/vocab6/tok.$f.tsv" --vocab-out "work/vocab6/voc.$f.tsv"
  python -m vlrtools.build_corpus --tokens "work/vocab6/tok.$f.tsv" --out "work/vocab6/corpus.$f.tsv"
done
python -m context_study.counts --out work/context_v1/counts --audit referee_audit
~~~

Check for 974,254 annotated records before deduplication. The count stage checks corpus hashes against referee_audit/verification.json and compares scores with the earlier implementation. Compressed-file hashes can vary with gzip headers. Resolve any mismatch before attributing results to a rerun.

## Fitting models and recomputing the reports

The original categorical training environment used PyTorch 2.5.1 and NumPy 1.26.4 on CUDA. These commands assume an existing GPU host. They do not provision machines. Run with assertions enabled. In a new experiment preserve its own summaries separately from the reference files.

~~~sh
set -e
export ORIGINAL=work/context_v1/study
for fold in ATAAAT ATACAT ATAGAT ATATAT ATTAAT ATTTAT
do
  for seed in 0 1 2
  do
    python -m context_study.run --mode study --device cuda --fold "$fold" --seed "$seed" --out "$ORIGINAL"
    (cd "$ORIGINAL/study-$fold-$seed" && sha256sum *.pt *.npy targets.npz *.json > SHA256SUMS)
  done
done
python -m context_study.report "$ORIGINAL"
python -m context_study.verify_study "$ORIGINAL"
python -m context_study.prefix_check "$ORIGINAL"
cp "$ORIGINAL/local-paired.json" context_study/local/paired.json
cp "$ORIGINAL/prefix.json" context_study/local/prefix.json
python -m context_study.matched_counts
python -m context_study.label_overlap "$ORIGINAL"
~~~

Follow [common-threshold sensitivity](context_study/COMMON_THRESHOLD.md) and [boundary checks](context_study/ANNOTATION.md) after the original fits. The [distributed ESM-2 study](esm_followup/DISTRIBUTED.md) is a separate optional, paid workflow. Its trainer uploads checkpoints and scores to the configured S3 destination. For each independent run set the seed in a fresh copy of prefix_plan.json on both hosts, leaving all other fields unchanged. Use 41, 42 and 43 and separate output directories. Restore the original plan for collection. See esm_followup/repeat_plan.json for the paired contrasts.

After producing all verified bundles, put the three downloaded ESM result directories under work/followup/esm41, esm42 and esm43 and the boundary membership file under work/followup/positionresults. Run `python -m context_study.export_scores "$ORIGINAL" --dest work/replayed_scores` to rebuild compact arrays separately. GPU retraining may produce numerical differences. The stored-loss check is deterministic.
