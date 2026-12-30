# A transformer with one preceding repeat outperforms a full-history count model on sea lamprey immune receptors

[Reproduction guide](REPRODUCE.md) · [Prediction task](paper_workspace/figures/context_design.pdf) · [Per-animal results](paper_workspace/figures/context_gain.pdf)

The planned comparison found little average benefit from earlier repeats once the transformer could see the previous one. In a post hoc comparison, this transformer outperformed a count model with access to all preceding repeats for all six larvae at each of three seeds. The mean difference was 0.214 bits per target (13.8% lower perplexity). Both models knew the receptor layout, upstream labels and target position. The transformer trained on all variable positions and the count model on positions two onward.

Run `python -m context_study.replay` with Python and NumPy to check the saved losses offline. The original experiments below addressed a different question.

## Original pipeline and archive

The original pipeline processes PacBio long reads from [Zia et al. (2024)](https://doi.org/10.3389/fimmu.2024.1427075) into module labels. CONTRACT.md and DEVIATIONS.md describe its definitions and changes. For the context study use the revised vocabulary rule in REPRODUCE.md.

## Install

    python -m venv .venv && .venv/bin/pip install -e .

The tokenisation and estimator stages need numpy and the standard library. `model.py`,
`train.py`, `run_matrix.py` and `sample.py` import PyTorch, so fitting or sampling the
model needs it too. Tests run with `pytest` from the repository root.

## Use

Three stages turn reads into tokens:

    vlrtools call-receptors --in reads.fastq --out molecules.tsv --stats s1.json
    vlrtools segment        --in molecules.tsv --out modules.tsv
    vlrtools build-vocab    --modules modules.tsv --tokens-out tokens.tsv \
                            --vocab-out vocab.tsv \
                            --holdout-animal ATAGAT --validation-animal ATTAAT

The rest are run as modules, because they take a corpus and not a read file:

    python -m vlrtools.build_corpus    --tokens tokens.tsv --out corpus.tsv
    python -m vlrtools.run_matrix      --tokens corpus.tsv --out-dir out --folds ATAGAT
    python -m vlrtools.sample          --checkpoint out/model.pt --tokens corpus.tsv \
                                       --out generated.tsv
    python -m vlrtools.markov_baseline --tokens corpus.tsv --holdout-animal ATAGAT \
                                       --tune-alpha 1 0.3 0.1 0.03 0.01 0.003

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
so it is systematic and not a sampling effect, and is consistent with the published count
including the terminal LRRve module which this annotator does not separate. Independently,
protein length modulo 24 concentrates 37.4% of molecules in one residue class against
4.2% for uniform, reproducing the paper's "multiples of approximate 24 aa" without being
told it.

## A note on what is not deposited

Two annotator-agreement checks and an inter-slot mutual information bound were run during
development and are described in `DEVIATIONS.md`. Their code is not deposited, because no
number in the manuscript rests on them and one of the three is recorded there as a
methodologically wrong first attempt. The checks that the manuscript does rely on are all
in `paper_workspace/`.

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
that `figures.py` plots, so a figure cannot drift from the number in the text.
`modelfree_results.py` and `controls.py` also need the tokenised corpora, which are too
large to deposit here.

### What is not here

The tokenised corpora and the raw reads. Reads are at SRA accession SRR29656293. The
corpora are archived with the dataset deposit and not here, because they
are larger than the code by two orders of magnitude.

## Citation and license

Use [CITATION.cff](CITATION.cff) to cite the software. The [MIT license](LICENSE)
covers the original source code in this repository. It does not relicense
the sequencing data, third-party materials, figures or manuscript.
