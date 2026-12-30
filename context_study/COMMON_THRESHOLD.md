# Sensitivity to variable-repeat identity

## Question

One of the six held-out folds, ATAGAT, used a 65% amino-acid identity threshold for LRRv. The others used 75%. The primary comparison was already known when the [sensitivity plan](common_plan.json) was written. All six folds here use 75% identity for LRRv. Each fold has its own vocabulary built without the test animal. This check changes the threshold for variable repeats only. It leaves upstream and downstream token assignment rules alone.

## How the comparison works

The four animals used to build the ATAGAT vocabulary were ATAAAT, ATACAT, ATTAAT and ATTTAT. ATATAT supplied the original validation set. All five non-test animals contributed to model fitting. We re-clustered 1,403,298 training occurrences (53,959 distinct strings) and rebuilt the label sequences from all 974,254 input records before deduplication. Original 65% assignments and the entire deduplicated ATAGAT file had to reproduce exactly. We then repeated the construction at 75%. The [direct check](common_audit.py) independently compares each distinct sequence to all same-length representatives, without the clustering prefilter. It checked [2,858,363 variable tokens](local/common75_audit.json) across the six fold corpora, including repeated use of animals in different folds.

The input hashes were unchanged for five folds, so we verified and reused their 45 original fits. The new ATAGAT fits use the same [training code](run.py) and [settings](protocol.json) for T0, T1 and Tfull, each with seeds 0, 1 and 2. The original protocol records expected sample sizes for the primary analysis. The sensitivity has its own cohort manifest and recomputes denominators after deduplication. The sensitivity report checks every target key, training source, score and checkpoint against each bundle's manifest. The count comparison repeats the inner animal splits for smoothing in all six folds.

## Results

Each cell gives the equal-animal mean reduction in log loss, in bits per target. Positive values favour the longer input. Deterministic counts have no seed variation. Transformer SDs are sample standard deviations of the three six-animal means.

| Predictor and added input | Original thresholds | Common 75% | Seed SD at 75% | Positive animals at 75% |
|---|---:|---:|---:|---:|
| Transformer, previous repeat | +0.678029 | +0.742693 | 0.001436 | 6/6 |
| Transformer, earlier repeats | −0.006695 | −0.000275 | 0.000080 | 2/6 |
| Counts, previous repeat | +0.526908 | +0.571368 | — | 6/6 |
| Counts, earlier repeats | +0.001349 | +0.001975 | — | 5/6 |

The transformer history gains at 75% were −0.000361, −0.000262 and −0.000202 bits for seeds 0, 1 and 2. Leave-one-animal-out means ranged from −0.001667 to +0.000897 bits. Count gains ranged from +0.001621 to +0.002520 when one animal was omitted. Neither model met the primary 1% perplexity benchmark for additional history. T1 still outperformed the corresponding count model in all six animals, by 0.239017 bits on average.

For ATAGAT alone, the history gain changed from −0.04379 to −0.00527 bits. Restricting the comparison to the same 8,889 positions gave −0.04939 and −0.00182 bits. The change in which targets were scored cannot by itself explain the difference. This comparison also changes the vocabulary, training set size and classification task, so it cannot identify a single causal mechanism.

The ordering by overlap held in each animal at both thresholds. Under the common rule, the transformer gained −0.01129 bits for new prefixes (31,181 targets), +0.00640 for familiar prefixes on private strings (54,795 targets) and +0.04728 for shared strings (15,754 targets). These were exploratory groups defined after the original study.

## Which targets changed?

There are 61,701 private strings and 85,976 eligible private targets at the common threshold. Unknown labels account for 48 of those targets (0.056%). The primary comparison had 58,150 private strings and 81,588 eligible private targets, 45 of them unknown (0.055%). The ATAGAT variable vocabulary grows from 262 to 748 labels. In that fold, 6 of 9,416 original private targets and 9 of 13,804 revised private targets have the unknown label.

The table follows a retained read ID and one-based variable position in ATAGAT from the original threshold to the common one. All positions are at least three. A read may disappear as a representative after deduplication even though the original molecule remains in the source data.

| At 65% | Private at 75% | Shared at 75% | No longer retained |
|---|---:|---:|---:|
| Private | 8,889 | 394 | 133 |
| Shared | 2,682 | 1,165 | 184 |
| Previously unretained | 2,233 | 2,026 | — |

Greedy clustering need not produce nested groups when the identity threshold changes. A finer threshold can move a previously private string into the shared set. The intersection controls which reads and positions enter the average. Even in this intersection the label space and training examples change, so only compare history gains computed within each representation. Comparing raw losses between the two vocabularies would confound prediction difficulty with label granularity.

## Reproduction

Run from the pipeline root with the original local module table, six vocabulary, token, corpus and statistics files, verified count manifest and per-fold tables, original 18 training bundles, and analysis summaries in context_study/local. The original study directory passed as ORIGINAL below contains study-ANIMAL-SEED directories. Use the existing project environment with Python, NumPy and PyTorch. The following commands perform local data preparation and analysis. Run the training loop on a CUDA host with the original study environment (PyTorch 2.5.1, NumPy 1.26.4). They do not provision cloud resources.

~~~sh
python -m context_study.common_vocab
python -m context_study.common_audit
python -m context_study.common_cohort
for seed in 0 1 2; do
  python -m context_study.run --mode study --device cuda --fold ATAGAT --seed "$seed" \
    --root work/common75/vocab6 --counts work/common75/counts --out work/common75/out || exit 1
  (cd "work/common75/out/study-ATAGAT-$seed" && sha256sum *.pt *.npy targets.npz *.json > SHA256SUMS)
done
python -m context_study.common_report "$ORIGINAL"
~~~

The archived run used the same files under the default paths inside a private staging bundle. Two independent g5.xlarge workers split the three seed bundles, each model on a single A10G. This is separate from the synchronised ESM experiment. The training archive SHA-256 was `8b951967a478d926030611f50a6ef0c817918425f1cd8c53105d5a0a76c3fc9f`. The [report](local/common75.json) records the protocol, input hashes, individual gains, seed means and all leave-one-animal-out means.
