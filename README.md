# vlrtools

A reproducible pipeline from PacBio long reads to module tokens for lamprey VLRB
repertoires, and the two pre-registered checks that decide whether the repertoire is
worth modelling.

Lamprey antigen receptors are built by copying short modules out of a genomic cassette
library and stacking them, so a receptor is naturally a short sequence of module tokens
rather than a long sequence of residues. Zia et al. (Front Immunol 2024;15:1427075)
sequenced six larvae and describe the pipeline that turns reads into annotated modules,
but do not release it. This is an implementation of that description, with every point
where the paper is silent marked rather than guessed.

## Install

    pip install -e .

`segment-pfam` additionally needs HMMER on PATH and the PF00560 HMM; every other stage
is numpy and the standard library.

## Use

    vlrtools call-receptors --in reads.fastq --out molecules.tsv --stats s1.json
    vlrtools segment        --in molecules.tsv --out modules.tsv
    vlrtools build-vocab    --modules modules.tsv --tokens-out tokens.tsv \
                            --vocab-out vocab.tsv \
                            --holdout-animal ATAGAT --validation-animal ATTAAT
    vlrtools gate3          --in tokens.tsv --holdout-animal ATAGAT --h0-bits 20.186

Every stage reads and writes TSV with a header, takes `--in` and `--out`, and never
mutates its input. `CONTRACT.md` defines the schemas.

## What it measured

On the full public library, SRA run SRR29656293, 3,199,280 reads:

| stage | measured |
|---|---|
| demultiplexed | six barcodes, 99.91% of barcoded reads, split 14.2-20.1% |
| molecules called | 1,095,811 |
| annotated | 974,254, giving 7,074,896 modules |
| mean LRRv per molecule | 2.0054 |

The paper reports a mean of 2.17 LRRv per molecule with two the most frequent count.
Mode is recovered exactly. The 0.16 shortfall is stable from 2,991 molecules to 974,254,
so it is systematic rather than sampling, and is consistent with the published count
including the terminal LRRve module which this annotator does not separate. Independently,
protein length modulo 24 concentrates 37.4% of molecules in one residue class against
4.2% for uniform, reproducing the paper's "multiples of approximate 24 aa" without being
told it.

## The two gates

`gate2` scores agreement between the published-motif annotator and an independent
PF00560 HMM. It corrects for phase first: PF00560 is 23 positions wide and anchors to a
repeat core rather than a module boundary, so uncorrected boundary agreement is near zero
even when both annotators are right. The result carries its own interpretation, including
why the residual disagreement is a strict-versus-tolerant difference between two kinds of
annotator rather than a defect.

`gate3` bounds how much inter-slot dependence any model could exploit, using contingency
tables and no model. It debiases against within-animal shuffles, which preserve an
animal's inherited cassettes and destroy only which modules travel together, and against
across-animal shuffles, whose difference gives the inherited component. It refuses to
close the gate unless a planted-effect power calibration shows the estimator could have
detected an effect at the margin, because the estimator attenuates downward on sparse
tables and that is the direction that would wrongly close a gate.

## Honesty notes

The paper gives literal motifs for four module types only. LRR-NT, CP, LRR-CT and the
signal peptide have no published consensus, only length filters, so this places them by
construction from the fixed lengths and marks every such boundary `fallback` in a `method`
column. `CONTRACT.md` lists every gap, every deviation from the published procedure, and
what each was measured to produce. No number in this repository was written down without
being measured by code here or read off the source paper, and which of the two is stated
in each case.

## Licence

MIT.

## What is in this repository

| path | contents |
|---|---|
| `vlrtools/` | the pipeline, reads to tokens to fitted model |
| `tests/` | unit tests; `pytest` from the repository root |
| `paper_workspace/` | the scripts that turn run outputs into the manuscript's numbers and figures |
| `results/` | every archived run output the manuscript cites |
| `infra/` | the job scripts and Terraform modules the cloud runs were launched with |

### Archived results

Each directory under `results/` is one batch of runs. Every result file records, in its own
`provenance` block, the commit it was produced at, the instance type, and the SHA-256 of the
corpus it read. The runs span six commits, which is why no single commit hash describes the
whole set.

| directory | what it holds |
|---|---|
| `n6/` | the six leave-one-animal-out folds of the main model, three seeds each |
| `gen/` | fitted models and sampling metadata for the generation experiment |
| `gen_tsv/` | the generated repertoires themselves, gzipped, scored by `score_generated.py` |
| `real300/`, `real3k/`, `three/` | the training-budget series at 300, 3,000 and 6,000 steps |
| `ladder/`, `ladder3k/` | the positional-injection ladder, a positive control |
| `clonenull/` | the clone-replicated corpus, which bounds the clonal-inflation artefact |
| `attrib/`, `range/` | per-slot attribution and the banded-attention range ablation |
| `ctrl/` | synthetic zero-dependence corpora, which bound the artefact floor |
| `das/` | the parsed germline cassette catalogue |
| `proxy_result.json` | the productive and stop-carrying arms |

### Regenerating the figures

```
python paper_workspace/collect_results.py
python paper_workspace/collect_model.py
python paper_workspace/score_generated.py
python paper_workspace/figures.py --proxy results/proxy_result.json
python paper_workspace/fig_schematic.py --out paper_workspace/figures
```

`collect_*.py` and `score_generated.py` read `results/` and write the `results_*.json` files
that `figures.py` plots, so a figure cannot drift from the number in the text. The
model-free estimates in `modelfree_results.py` and the germline control in `controls.py`
additionally need the tokenised corpora, which are deposited separately for size.

### What is not here

The tokenised corpora and the raw reads. Reads are at SRA accession SRR29656293. The
corpora are archived with the dataset deposit rather than in this repository, because they
are larger than the code by two orders of magnitude.
