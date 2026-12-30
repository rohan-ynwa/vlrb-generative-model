# Does protein pretraining change the value of earlier variable modules?

## Why this experiment

The primary study showed that knowing the immediately preceding LRRv is valuable in another animal. It found little average incremental gain from revealing additional history, with some sensitivity to which annotated rows were scored. An ID-based model has to learn similarity between module labels from the five training animals. An encoder trained on amino-acid sequences can bring a different similarity structure to the task.

The [study plan](prefix_plan.json) specifies an [ESM-2 8M encoder](https://huggingface.co/biohub/esm2_t6_8M_UR50D/tree/c731040fcd8d73dceaa04b0a8e6329b345b0f5df) and four conditions. The comparison uses the same six animals as the primary analysis.

## Four paired conditions

| Encoder initialization | One preceding variable module | Every preceding variable module |
|---|---|---|
| Released weights | pre_one | pre_full |
| Random, identical architecture | random_one | random_full |

Each input contains only allowed modules. Turn each previous training-vocabulary ID into its 24-residue representative. Use 24 unknown amino-acid symbols for an out-of-vocabulary ID. Concatenate the permitted variable modules in order, add start and end tokens and pool the last visible module's 24 output vectors. Even though the encoder is bidirectional, the target and suffix never enter it. The prediction head also receives the fixed upstream IDs, total k and target position j. The output categories are the variable IDs seen in the training animals. An identical seed initializes the prediction head in all conditions within a paired run.

Compare mean losses on the same 81,588 private targets from position three onward. Positive pre_one minus pre_full favors older context with pretraining. A second contrast subtracts the corresponding random-initialization gain. Positive interaction means that extra history helped more under pretraining. Compare losses at each history length as well. A model can improve at both lengths without using older history more effectively. The random arm has the same optimization budget. It is a control for initialization at this budget and cannot establish what a fully tuned scratch model could do. Neither arm establishes that ESM is essential. No claim about evolutionary origins follows from prior exposure to protein data.

## Distributed execution

The [trainer](distributed.py) runs one process on each of two EC2 g5.xlarge instances. PyTorch DistributedDataParallel uses NCCL. A seeded global sampler draws one target position proportionally to its frequency and draws 256 examples at that position with replacement. Ranks split that batch into two halves. Sampling covers positions two and later, and the schedule is paired across the four conditions. Each fit has 512 AdamW updates with bfloat16 autocast. The learning rates are 0.0001 for the encoder and 0.001 for the readout. These short runs explore transfer at fixed compute. They use a different budget, architecture and training population than the main ID study.

Before training, compare one float32 SGD update split across ranks to a serial copy on the same 32 examples. Compare all parameter hashes between ranks. Then time a matched training-only example stream on one versus two GPUs. Six warmup updates precede 30 timed updates. The two-rank timing takes the slower rank. It includes batch preparation and gradient synchronization and excludes scoring and uploads. This is one short fixed-batch benchmark. It does not identify the bottleneck by itself. NCCL logged that the optional AWS OFI plugin could not initialize. The collective tests are the check that distributed execution still worked.

Each fit also checks that an encoder weight changed and that both ranks finish with identical parameter hashes. Evaluation partitions each eligible test position between the two ranks and sums the disjoint per-example loss arrays. The [collector](collect.py) checks the downloaded loss arrays against the local count tables, validates rank hashes and computes paired animal means. Per-target scores with j below three are sentinel zeros and are excluded. No checkpoints need to be downloaded for this check.

## Results of the two-node run

All 24 fits completed with seed 41 on 29 December 2026. The [verified report](verified-41.json) includes fold-level scores, counts, run settings, rank hashes, model file digests and peak allocated GPU memory. The six tables agreed with the original study's target keys. The two ranks agreed on every final parameter hash and each encoder changed. The 24 checkpoint files stayed in S3. The collector verified the downloaded score tables, without independently downloading and rehashing the weights.

| Initialisation | Previous only | Full history | Gain from earlier history | Animals improved |
|---|---:|---:|---:|---:|
| Pretrained | 4.11692 | 4.19423 | −0.07731 | 0/6 |
| Random | 4.19129 | 4.28038 | −0.08909 | 0/6 |

The score is in bits per target, averaged equally across animals on 81,588 private targets. Compared with the same architecture at random initialisation, pretraining saved 0.07437 bits for one preceding module and 0.08615 for full history, with gains in every animal at both lengths. The difference between the two improvements was +0.01178 bits (4/6 animals positive). Among the 29,014 new prefixes, full history cost the pretrained model 0.13693 bits per target. These estimates address a fixed 512-update budget. They cannot tell us how much of the difference reflects optimisation, pretraining exposure or the sequence representation.

On the same global batch of 256, one A10G processed 4,712 targets/s and two A10Gs on separate hosts processed 4,006 targets/s (0.850×). This short timing showed lower throughput on two hosts. The largest absolute parameter difference from a serial float32 SGD update was 2.98 × 10⁻⁸. This verifies synchronised training for the probe, without demonstrating a scaling advantage.

The run used PyTorch 2.5.1+cu124, NCCL 2.21.5 and Transformers 4.46.3. The archive for run esm-prefix-20261229T155130Z had SHA-256 `6bd8547cb327b0ef5bb1daa9e3825370dc76114756d88422942e3d19dd6f0176`. Both jobs exited successfully by 16:16:47 UTC. EC2 termination, disk deletion and removal of the temporary security group were confirmed by 16:22:12 UTC.

## Reproduction

Use the original frozen study archive plus context_study/prefix_check.py, esm_followup/distributed.py and esm_followup/prefix_plan.json on both machines. Put config.json, model.safetensors and vocab.txt from the linked checkpoint in esm8 on each machine. The weight digest must match prefix_plan.json. Use the Python versions in the original study plus transformers 4.46.3, safetensors 0.5.3 and huggingface_hub 0.26.5. Set WORLD_SIZE=2, RANK=0 or 1, MASTER_ADDR to the leader's private address, MASTER_PORT to the rendezvous port and BASE to a new private S3 prefix for this pair of workers. Run python -m esm_followup.distributed on both hosts. The job writes the results to BASE/out. Retain the JSON and NPZ files in a fresh results directory and run python -m esm_followup.collect with that directory as its argument.

## Three paired seeds

Seeds 42 and 43 repeated the four conditions on the same six animals after the seed 41 results were available. The [repeat plan](repeat_plan.json) fixes how to combine the 72 fits. Run `python -m esm_followup.repeats work/followup` from the pipeline with the three small result directories esm41, esm42 and esm43. The [combined report](paired_repeats.json) gives paired differences and losses, all seed means, seed SDs and animal means. Use these estimates for the paper. The section above records the original pilot.

| Gain in bits per private target | Seed 41 | Seed 42 | Seed 43 | Mean | Sample SD across seeds | Positive animal means |
|---|---:|---:|---:|---:|---:|---:|
| Earlier modules, pretrained | −0.07731 | −0.05907 | −0.02677 | −0.05438 | 0.02559 | 0/6 |
| Earlier modules, random | −0.08909 | −0.06581 | −0.06227 | −0.07239 | 0.01457 | 0/6 |
| Pretraining, previous only | +0.07437 | +0.09002 | +0.06433 | +0.07624 | 0.01295 | 6/6 |
| Pretraining, full history | +0.08615 | +0.09677 | +0.09983 | +0.09425 | 0.00718 | 6/6 |
| Difference of history gains | +0.01178 | +0.00674 | +0.03551 | +0.01801 | 0.01536 | 5/6 |

At seed 43 the pretrained model benefited from a longer input in two animals. At seed 42 the pretrained model improved on random initialisation for the full prefix in five. Interpret the animal column after averaging seeds. The training sets overlap. Each random seed is reused across folds.

The repeat job esm-repeats-20261229T211230Z finished on both ranks at 21:45:29 UTC on 29 December 2026. Its archive SHA-256 was `0ba1bd41e91db25d07831c834585e3dbb9ec2a54ed6fe2f69d2f1abf0d9e9c53`. Each seed produced 24 remote checkpoints, six score arrays and eight JSON reports. Both ranks agreed on final parameter hashes in every fit. The two-node to one-node throughput ratios at global batch 256 were 0.850, 0.656 and 0.697 for seeds 41, 42 and 43. This demonstrates synchronized multi-node training. The single GPU was faster in all three short benchmarks.
