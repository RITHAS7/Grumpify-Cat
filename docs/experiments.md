# Grumpify Cat CycleGAN Experiment Log

This log records configuration, benchmark, and training-log evidence available in
the repository. A configuration value is not evidence that an outcome occurred.
In particular, training wall time and peak training GPU memory are not present
in the run logs. Validation image observations and failure cases are left
unassessed unless explicitly recorded below.

## Dataset and evaluation protocol

The split manifest is [`configs/dataset_splits.json`](../configs/dataset_splits.json)
(seed `42`):

| Split | Domain A | Domain B |
|---|---:|---:|
| Train | 70 | 171 |
| Validation | 8 | 21 |
| Test (held out) | 10 | 22 |

Use the train split for optimization and validation split for model or
hyperparameter selection. Keep the test split out of all selection decisions;
evaluate it only after choices are fixed. The checked-in training metrics do
not include test-set results, and this log makes no claim that the test split
has been evaluated.

## Shared 256px training setup

The three logged 256px runs share these settings, from their YAML configs:

| Setting | Value |
|---|---|
| Image resolution | 256 × 256 |
| Batch size / workers | 1 / 0 |
| Seed | 42 |
| Model | Two ResNet generators (6 residual blocks each) and two PatchGAN discriminators |
| Generator channels | 3 input, 3 output; base width 64 |
| Precision | AMP / mixed precision enabled |
| Optimizers | Adam; generator and each discriminator learning rate `0.0002`; betas `(0.5, 0.999)` |
| Training schedule | 100 epochs; LR decay starts at epoch 50 |
| Replay pool | 50 images per domain |
| Sampling / checkpoint interval | Every 5 epochs |

Architecture details are implemented in
[`src/models/cyclegan.py`](../src/models/cyclegan.py),
[`src/models/generator.py`](../src/models/generator.py), and
[`src/models/discriminator.py`](../src/models/discriminator.py).

## Completed training runs

The CSV values below are the recorded **epoch 100 training losses**. They are
not validation scores or image-quality metrics. The aggregate generator loss
changes scale when its loss weights change, so it is not directly comparable
across these configurations as a standalone quality measure.

| Experiment | Hypothesis / change | `lambda_cycle` / `lambda_identity` | Resolution, precision | Checkpoint epochs | Epoch 100 logged training losses: G / cycle A,B / identity A,B |
|---|---|---:|---|---|---|
| `grumpifycat_256_baseline` | Reference configuration; no separate hypothesis is recorded. | `10.0 / 5.0` | 256px, AMP | 5, 10, …, 100 | `3.3631` / `0.0766, 0.0882` / `0.0602, 0.0727` |
| `grumpifycat_256_baseline_identity_2_5` | Configuration tests reducing `lambda_identity` from `5.0` to `2.5`; an explicit hypothesis is not recorded. | `10.0 / 2.5` | 256px, AMP | 5, 10, …, 100 | `3.4045` / `0.0804, 0.0970` / `0.0738, 0.0918` |
| `grumpifycat_256_baseline_cycle_5` | Configuration tests reducing `lambda_cycle` from `10.0` to `5.0`; an explicit hypothesis is not recorded. | `5.0 / 5.0` | 256px, AMP | 5, 10, …, 100 | `2.4618` / `0.0832, 0.0984` / `0.0602, 0.0698` |

The two variants change only the named loss weight relative to the baseline;
their other listed training settings are shared. Each run has 100 rows in its
`metrics.csv` and checkpoint files at 5-epoch intervals through epoch 100.
Validation sample grids are present at epoch 0 and every 5 epochs through 100.

| Experiment | Training duration | Peak GPU memory during training | Validation image observations | Observed failure cases | Comparison and conclusion |
|---|---|---|---|---|---|
| `grumpifycat_256_baseline` | Not recorded. | Not recorded. | Not recorded; sample artifacts exist under `outputs/grumpifycat_256_baseline/validation_samples/`. | Not recorded in the training metrics. | Reference for the two loss-weight variants. No image-quality conclusion is recorded. |
| `grumpifycat_256_baseline_identity_2_5` | Not recorded. | Not recorded. | Not recorded; sample artifacts exist under `outputs/grumpifycat_256_baseline_identity_2_5/validation_samples/`. | Not recorded in the training metrics. | Compared with baseline, the epoch 100 logged losses are shown above. Loss values alone do not establish better translation quality. |
| `grumpifycat_256_baseline_cycle_5` | Not recorded. | Not recorded. | Not recorded; sample artifacts exist under `outputs/grumpifycat_256_baseline_cycle_5/validation_samples/`. | Not recorded in the training metrics. | Compared with baseline, the epoch 100 logged losses are shown above. The different cycle-loss weight changes the objective scale; no image-quality conclusion is recorded. |

Source run records:

- Baseline: [`configs/grumpifycat_baseline.yaml`](../configs/grumpifycat_baseline.yaml),
  [`outputs/grumpifycat_256_baseline/metrics.csv`](../outputs/grumpifycat_256_baseline/metrics.csv),
  [`checkpoints/grumpifycat_256_baseline/`](../checkpoints/grumpifycat_256_baseline/)
- Lower identity weight: [`configs/grumpifycat_baseline_exp02_identity.yaml`](../configs/grumpifycat_baseline_exp02_identity.yaml),
  [`outputs/grumpifycat_256_baseline_identity_2_5/metrics.csv`](../outputs/grumpifycat_256_baseline_identity_2_5/metrics.csv),
  [`checkpoints/grumpifycat_256_baseline_identity_2_5/`](../checkpoints/grumpifycat_256_baseline_identity_2_5/)
- Lower cycle weight: [`configs/grumpifycat_baseline_exp03_cycle.yaml`](../configs/grumpifycat_baseline_exp03_cycle.yaml),
  [`outputs/grumpifycat_256_baseline_cycle_5/metrics.csv`](../outputs/grumpifycat_256_baseline_cycle_5/metrics.csv),
  [`checkpoints/grumpifycat_256_baseline_cycle_5/`](../checkpoints/grumpifycat_256_baseline_cycle_5/)

## GPU benchmark (not a completed training run)

The benchmark reports use an NVIDIA GeForce RTX 5060 Laptop GPU with
`8123.75 MiB` total memory. They benchmarked 20 measured iterations after 50
warm-up iterations, with data loading included, batch size 1, and 171
iterations per estimated epoch. Peak memory below is **benchmark memory**, not
measured full-training memory. Epoch durations are estimates derived from the
short benchmark, not observed training durations.

| Benchmark report | Resolution / precision | Seconds per iteration | Peak allocated / reserved MiB | Estimated 100-epoch duration |
|---|---|---:|---:|---:|
| `lsn_21_gpu_benchmark.json` | 128px / FP32 | 0.0762 | 736.2 / 886 | 21m 43s |
| `lsn_21_gpu_benchmark.json` | 128px / AMP | 0.0584 | 562.9 / 646 | 16m 40s |
| `lsn_21_gpu_benchmark.json` | 256px / FP32 | 0.4762 | 2290.6 / 2758 | 2h 15m 44s |
| `lsn_21_gpu_benchmark.json` | 256px / AMP | 0.1224 | 1244.9 / 1368 | 34m 54s |
| `lsn_21_gpu_benchmark_while_gaming.json` | 128px / FP32 | 0.1416 | 736.2 / 886 | 40m 21s |
| `lsn_21_gpu_benchmark_while_gaming.json` | 128px / AMP | 0.1086 | 562.9 / 646 | 30m 57s |
| `lsn_21_gpu_benchmark_while_gaming.json` | 256px / FP32 | 0.9417 | 2290.6 / 2758 | 4h 28m 23s |
| `lsn_21_gpu_benchmark_while_gaming.json` | 256px / AMP | 0.2190 | 1244.9 / 1368 | 1h 2m 26s |

The reports record benchmark speedups for AMP over FP32 of `1.30×` at 128px
and `3.89×` at 256px in the non-gaming run. During the gaming run, the reported
speedups were `1.30×` and `4.30×`, respectively. These are benchmark results,
not evidence of changed translation quality. The AMP smoke/checkpoint test at
128px reported finite losses and a successful save/resume, including restored
scaler and replay-buffer state.

The reports also record skipped optimizer steps during AMP warm-up (at 256px:
3 generator and 2 per discriminator in both reports; at 128px: 4 generator
and 1 per discriminator). They report no skipped steps in the subsequent 20
measured iterations. These warm-up skips are benchmark diagnostics, not
documented failures in the 100-epoch training CSVs.

Full benchmark records:
[`experiments/benchmark_results/lsn_21_gpu_benchmark.json`](../experiments/benchmark_results/lsn_21_gpu_benchmark.json)
and
[`experiments/benchmark_results/lsn_21_gpu_benchmark_while_gaming.json`](../experiments/benchmark_results/lsn_21_gpu_benchmark_while_gaming.json).

## Conclusion and next experiment

The available records confirm that the three 256px AMP configurations ran
through epoch 100 and produced training metrics and periodic checkpoints. The
logs do not record manual validation-image observations, validation metrics,
actual training duration, or peak memory during those training runs; no
quality ranking between the three runs can therefore be supported here.

**Proposed next experiment:** compare the three runs' fixed validation sample
grids with a documented, preselected visual rubric, using validation data only
to assess or select checkpoints. Record the observations and any failure
cases. Once the model/checkpoint and settings are fixed, evaluate the held-out
test split once and report those results separately; do not use test results
for hyperparameter selection.

## Unperformed experiment template

Copy this section for future runs. Keep unknown values as placeholders until
they are backed by a config, log, benchmark, or recorded validation review.

### `[Experiment name]` — `[not performed / in progress / completed]`

- **Hypothesis:**
- **Dataset split and counts:**
- **Model architecture:**
- **Image resolution:**
- **Precision:**
- **Hyperparameters:**
- **Training duration (measured):**
- **Peak GPU memory (training):**
- **Checkpoint epochs:**
- **Validation image observations:**
- **Observed failure cases:**
- **Comparison with baseline:**
- **Conclusion:**
- **Proposed next experiment:**


## Hyperparameter Experimentation

Three CycleGAN configurations were trained for 100 epochs at 256×256 resolution using FP16 automatic mixed precision, with 17,100 training iterations per configuration.

The baseline used a cycle consistency weight of 10 and an identity weight of 5. It demonstrated strong reconstruction and identity preservation while successfully learning target-domain coloration and facial markings.

The second experiment reduced the identity weight to 2.5 while retaining the original cycle consistency weight. Qualitative inspection indicated faster appearance transformation in some intermediate outputs, but also increased visual artifacts and unwanted changes. The final combined identity loss increased by approximately 24.6% compared with the baseline.

The third experiment reduced the cycle consistency weight to 5 while retaining the original identity weight. It produced promising final translations in both directions, although intermediate outputs exhibited noticeable artifacts. Its final combined cycle reconstruction loss increased by approximately 10.2% relative to the baseline.

None of the three configurations demonstrated convincing transformation of facial expression on the monitored validation pair. The models primarily learned changes in fur coloration, facial markings, eye coloration and nose appearance while preserving much of the original facial geometry.

Possible explanations include the local receptive field of the PatchGAN discriminator, the information-preserving nature of cycle consistency, limited training data and the absence of explicit facial expression supervision.

These experiments demonstrate the trade-off between target-domain translation and source-image preservation. Final model selection requires evaluation across a broader set of validation images rather than relying solely on training losses or a single validation pair.