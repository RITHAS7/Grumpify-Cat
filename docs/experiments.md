# Five CycleGAN experiments

[Project overview](../README.md) · [Validation tables](evaluation.md) · [Test report](final_evaluation.md)

The main question was whether a stronger translation could preserve the input cat’s pose while changing its markings and expression. I varied the loss weights, generator depth and training schedule in separate comparisons.

## Run design

| Run and configuration | Blocks | Epochs | Decay starts | Cycle weight | Identity weight |
|---|---:|---:|---:|---:|---:|
| [01 · Baseline](../configs/grumpifycat_baseline.yaml) | 6 | 100 | 50 | 10 | 5 |
| [02 · Lower identity](../configs/grumpifycat_baseline_exp02_identity.yaml) | 6 | 100 | 50 | 10 | 2.5 |
| [03 · Lower cycle](../configs/grumpifycat_baseline_exp03_cycle.yaml) | 6 | 100 | 50 | 5 | 5 |
| [04 · Deeper generator](../configs/grumpifycat_baseline_exp04_resnet.yaml) | 9 | 100 | 50 | 10 | 5 |
| [05 · Longer schedule](../configs/grumpifycat_baseline_exp04_resnet_extended.yaml) | 9 | 200 | 100 | 10 | 5 |

The extended configuration retains the exp04 filename. Its experiment name ends in resnet_9_extended. Experiment 05 changes both the duration and the decay schedule relative to 04.

## What changed

1. **Baseline.** The model learned dark facial markings and a light muzzle. The head usually stayed in place, and the expression often remained similar.
2. **Identity weight.** Reducing this penalty allowed more appearance changes. The lowest mean A identity MAE came from this run, but B identity SSIM fell from 0.8872 to 0.8486. The two directions responded differently.
3. **Cycle weight.** The weaker round-trip constraint coincided with faster visible colour changes in the training previews and intermittent artifacts. This run had the lowest validation cycle SSIM in both domains.
4. **Depth.** With the baseline schedule and loss weights, raising depth from six to nine blocks reduced A cycle MAE from 0.0794 to 0.0670. This was the lowest A cycle MAE across the five runs.
5. **Duration.** The extended run raised B identity SSIM from 0.8879 to 0.9165. It gave strong facial markings but sometimes overshot contrast. It was selected after reviewing the validation results.

The previews are qualitative observations. Total generator losses have different scales when the weights change. Comparing them alone would favour runs with smaller coefficients.

## Reproduction notes

- The saved [seed-42 split](../configs/dataset_splits.json) uses 70 A and 171 B training images. The 286 × 286 RGB images are randomly cropped to 256 × 256 and flipped horizontally with probability 0.5. Validation and test use a deterministic resize.
- [Unpaired sampling](../src/data/dataset.py) cycles through A indices and draws B with replacement. Batch size 1 gives 171 steps per epoch. One epoch can repeat or miss individual B images.
- The longer schedule therefore has 34,200 planned training iterations. Adam starts at 0.0002 with betas 0.5 and 0.999. Each discriminator has a replay pool of 50 images. The learning rate decays linearly in the second half.
- Training used mixed precision on an RTX 5060 Laptop GPU with 8 GB of VRAM. The [six-block benchmark](../experiments/benchmark_results/lsn_21_gpu_benchmark.json) measured 0.1224 seconds per iteration with AMP versus 0.4762 with FP32 at 256 × 256. These short timings cover 20 measured iterations after 50 warmups. They cannot establish the nine-block run duration.

To repeat an experiment, copy the YAML and choose a new experiment name to protect earlier checkpoints and logs. Run from the project root.

```bash
python train.py --config configs/my_run.yaml
python train.py --config configs/my_run.yaml --resume checkpoints/my_run/latest.pth
```

The second command is for an interrupted run whose experiment name is my_run. Keep the architecture, split and scheduler settings consistent when resuming.
