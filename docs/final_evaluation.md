# Experiment 05 · Test report

[Validation decision](evaluation.md) · [Per-image test data](metrics/exp05_test.csv) · [Summary JSON](metrics/exp05_summary.json) · [Baseline data](metrics/baseline_test.csv)

**The selected model retained the source image well enough to reconstruct many portraits, but it sometimes damaged the eyes in the intermediate translation.** The reverse generator could recover detail even when the visible translation was poor.

The archive contains 10 Russian Blue and 22 Grumpy Cat test images, each with an original, translation, reconstruction and identity output. All 128 files decoded at 256 × 256. The 32 unique source filenames match the saved test manifest and do not overlap validation filenames. All 192 metric entries are finite. The reported means and sample standard deviations agree with the per-image CSV within rounding.

## Preservation on unseen inputs

Each row compares the earlier six-block baseline and Experiment 05 on matching test filenames. The validation column uses different images. The final column counts test images on which Experiment 05 improved over the baseline.

### Russian Blue

| Metric | 05 validation | 01 test | 05 test ± SD | Improved |
|---|---:|---:|---:|---:|
| Cycle MAE ↓ | 0.0683 | 0.0812 | 0.0714 ± 0.0248 | 5/10 |
| Cycle PSNR (dB) ↑ | 22.51 | 20.68 | 21.62 ± 2.90 | 6/10 |
| Cycle SSIM ↑ | 0.8156 | 0.7978 | 0.8091 ± 0.0443 | 7/10 |
| Identity MAE ↓ | 0.0769 | 0.0720 | 0.0655 ± 0.0217 | 7/10 |
| Identity PSNR (dB) ↑ | 22.66 | 22.07 | 22.67 ± 3.13 | 6/10 |
| Identity SSIM ↑ | 0.8788 | 0.8687 | 0.8848 ± 0.0338 | 8/10 |

### Grumpy Cat

| Metric | 05 validation | 01 test | 05 test ± SD | Improved |
|---|---:|---:|---:|---:|
| Cycle MAE ↓ | 0.0441 | 0.0479 | 0.0444 ± 0.0176 | 16/22 |
| Cycle PSNR (dB) ↑ | 24.93 | 24.32 | 24.80 ± 2.50 | 16/22 |
| Cycle SSIM ↑ | 0.8395 | 0.8156 | 0.8289 ± 0.0561 | 18/22 |
| Identity MAE ↓ | 0.0314 | 0.0410 | 0.0351 ± 0.0197 | 20/22 |
| Identity PSNR (dB) ↑ | 28.21 | 26.10 | 27.60 ± 3.54 | 21/22 |
| Identity SSIM ↑ | 0.9165 | 0.8710 | 0.9025 ± 0.0501 | 22/22 |

Cycle SSIM fell by 0.0065 on A and 0.0106 on B from validation to test. A cycle PSNR fell by 0.89 dB. These modest differences are consistent with similar reconstruction on these two splits. The small samples and single training run per configuration limit broader claims.

The final model improved all 12 means over the baseline. For A, mean cycle MAE fell by about 12%, yet only five of ten images improved. The size of individual improvements matters as much as the count. The baseline test was inspected earlier, so this is a descriptive comparison on an already viewed benchmark.

## Visual audit

Read each row left to right. The last image uses a second generator to reverse the translation. These examples were chosen to illustrate specific behaviours. They do not estimate how often each failure occurs.

| Source | Translation | Reconstruction |
|---|---|---|
| ![Input](examples/blue-original.png) | ![Translation](examples/blue-translated.png) | ![Round trip](examples/blue-reconstructed.png) |
| A2B · `Russian_Blue_175` | Dark mask and pale muzzle. The mouth remains slightly open. | Cycle SSIM 0.843 |
| ![Input](examples/grumpy-original.png) | ![Translation](examples/grumpy-translated.png) | ![Round trip](examples/grumpy-reconstructed.png) |
| B2A · `C-Spsk5UwAAOzAK` | Grey fur and green eyes with the frontal pose retained. | Cycle SSIM 0.853 |
| ![Input](examples/pose-original.png) | ![Translation](examples/pose-translated.png) | ![Round trip](examples/pose-reconstructed.png) |
| A2B · `Russian_Blue_179` | The lowered head remains visible, though the fur becomes warmer. | Cycle SSIM 0.831 |
| ![Input](examples/spill-original.png) | ![Translation](examples/spill-translated.png) | ![Round trip](examples/spill-reconstructed.png) |
| A2B · `Russian_Blue_143` | Green colour spills below the chin. | Cycle SSIM 0.778 |
| ![Input](examples/eye-original.png) | ![Translation](examples/eye-translated.png) | ![Round trip](examples/eye-reconstructed.png) |
| A2B · `Russian_Blue_61` | One eye becomes almost entirely white. | Cycle SSIM 0.769 |
| ![Input](examples/mask-original.png) | ![Translation](examples/mask-translated.png) | ![Round trip](examples/mask-reconstructed.png) |
| B2A · `31184253_167454073` | Both eyes lose definition despite the high round-trip score. | Cycle SSIM 0.863 |

The last example is a useful counterexample to using cycle SSIM as a translation score. It measures the third image against the first. A user downloading the second image still sees the eye failure.

For a demo, start with a centered face in even light. Show one failure alongside a strong result. Describe the output as appearance translation. Facial geometry and expression changes remain inconsistent.
