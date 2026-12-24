# Validation and model selection

[Experiment design](experiments.md) · [Final test report](final_evaluation.md)

**Selection: Experiment 05, nine residual blocks and 200 epochs.** The longer schedule preserved more structure on average and produced convincing dark masks and light muzzles in several frontal portraits. Experiment 04 remained competitive on difficult close-ups.

## Protocol

Each run used the same eight A and 21 B validation photographs. One row represents one source image under one model. The [145 rows](metrics/all_metrics.csv) are repeated observations of 29 images. The [directory mapping](metrics/runs.csv) corrects a positional label swap between the identity and cycle variants in the first comparison.

For an A input, cycle compares the input with A → B → A. Identity passes that same A image through the B → A generator once. For B the directions reverse. These comparisons have defined references. An unrelated B portrait is unsuitable as pixel-level ground truth for A → B.

The evaluator converts model outputs to RGB floats in [0, 1] before saving PNGs. MAE averages absolute pixel error. PSNR is −10 log₁₀(MSE) dB for this range. SSIM compares local luminance, contrast and structure. Tables report arithmetic means of per-image metrics, including per-image PSNR. Bold marks the best mean in each column.

## Russian Blue inputs · 8 images

| Run | Cycle MAE ↓ | Cycle PSNR (dB) ↑ | Cycle SSIM ↑ | Identity MAE ↓ | Identity PSNR (dB) ↑ | Identity SSIM ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 0.0794 | 21.44 | 0.8019 | 0.0852 | 21.54 | 0.8651 |
| Identity 2.5 | 0.0686 | 21.99 | 0.8049 | **0.0752** | 22.28 | 0.8585 |
| Cycle 5 | 0.0800 | 21.42 | 0.7878 | 0.0806 | 22.21 | 0.8723 |
| 9 blocks / 100 ep | **0.0670** | 22.08 | 0.8059 | 0.0804 | 22.03 | 0.8662 |
| 9 blocks / 200 ep | 0.0683 | **22.51** | **0.8156** | 0.0769 | **22.66** | **0.8788** |

## Grumpy Cat inputs · 21 images

| Run | Cycle MAE ↓ | Cycle PSNR (dB) ↑ | Cycle SSIM ↑ | Identity MAE ↓ | Identity PSNR (dB) ↑ | Identity SSIM ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 0.0480 | 24.35 | 0.8247 | 0.0374 | 26.75 | 0.8872 |
| Identity 2.5 | 0.0504 | 23.73 | 0.8099 | 0.0464 | 24.73 | 0.8486 |
| Cycle 5 | 0.0539 | 23.22 | 0.7953 | 0.0377 | 26.82 | 0.8855 |
| 9 blocks / 100 ep | 0.0457 | 24.79 | 0.8290 | 0.0356 | 27.17 | 0.8879 |
| 9 blocks / 200 ep | **0.0441** | **24.93** | **0.8395** | **0.0314** | **28.21** | **0.9165** |

## Why select 05?

- Experiment 05 led 10 of 12 domain-level means. Experiment 04 had lower A cycle MAE, and Experiment 02 had lower A identity MAE.
- Compared with 04, cycle SSIM increased on 5 of 8 A images and 15 of 21 B images. A single strong result can shift the smaller A average substantially.
- On Russian Blue 77, the longer run produced a more distinct mask. On the extreme close-up of Russian Blue 116, it exaggerated contrast and colour. Several models struggled with the bright eyes in Russian Blue 226.

The decision combines preservation metrics and visual inspection. It does not establish a statistically significant preference or a reliable expression change. A blinded comparison of translations for target appearance, pose preservation and artifacts would directly address that question.
