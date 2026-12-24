# Final Grumpify Cat CycleGAN Evaluation

## Scope and interpretation

This report summarizes the final baseline CycleGAN evaluation using the
repository's recorded split manifest, baseline configuration, validation
comparison CSV, test metrics CSV, test summary JSON, and experiment
documentation. The metrics in this report measure reconstruction fidelity:

- **Cycle MAE/PSNR/SSIM** compare an original image with its round-trip
  reconstruction.
- **Identity MAE/PSNR/SSIM** compare an original image with the output from a
  generator applied to an image from the target domain.

These metrics do not directly measure whether a translated image is a realistic
cat in the target domain.

## Final model architecture

The final selected model is
`grumpifycat_256_baseline`. Its architecture consists of:

- Two ResNet generators, `G_AB` and `G_BA`.
- Three RGB input/output channels and a base width of 64 channels.
- Two downsampling convolutions, six residual blocks, two transposed
  convolution upsampling stages, instance normalization, ReLU activations, and
  reflection padding.
- A Tanh output activation.
- Two 3-channel PatchGAN discriminators, `D_A` and `D_B`, with a 64-channel
  base width and LeakyReLU activations.

The implementation is recorded in
[`src/models/generator.py`](../src/models/generator.py),
[`src/models/discriminator.py`](../src/models/discriminator.py), and
[`src/models/cyclegan.py`](../src/models/cyclegan.py).

## Final hyperparameters

The baseline configuration is
[`configs/grumpifycat_baseline.yaml`](../configs/grumpifycat_baseline.yaml).

| Setting | Value |
|---|---:|
| Experiment name | `grumpifycat_256_baseline` |
| Random seed | 42 |
| Input resolution | 256 x 256 |
| Batch size | 1 |
| Data-loader workers | 0 |
| Generator/discriminator input channels | 3 / 3 |
| Residual blocks per generator | 6 |
| Generator/discriminator base channels | 64 |
| Epochs | 100 |
| Learning rate decay start | Epoch 50 |
| Generator learning rate | 0.0002 |
| Discriminator learning rates | 0.0002 each |
| Adam beta values | `(0.5, 0.999)` |
| Cycle loss weight | 10.0 |
| Identity loss weight | 5.0 |
| Replay pool size | 50 images per domain |
| Precision | AMP/mixed precision |
| Validation sample interval | 5 epochs |
| Checkpoint interval | 5 epochs |

The run produced 17,100 training iterations. The final/logged epoch-100
generator loss was `3.3631379869`; the combined logged cycle losses were
`0.0765813222` and `0.0882285354`, and the combined logged identity losses
were `0.0602071156` and `0.0727189825`. These are training objective values,
not the separate validation or test reconstruction metrics below.

## Dataset splits

The split manifest is
[`configs/dataset_splits.json`](../configs/dataset_splits.json), with seed 42.
The manifest records the following domain sizes:

| Split | Domain A | Domain B | Total |
|---|---:|---:|---:|
| Train | 70 | 171 | 241 |
| Validation | 8 | 21 | 29 |
| Test | 10 | 22 | 32 |

The validation set was used for model and hyperparameter comparison. The test
set was evaluated only after the baseline selection was fixed and held out from
training and selection decisions.

## Baseline model selection

The baseline was selected as the final reference rather than because a
recorded validation test proved it superior on every metric:

1. It is the reference configuration and is explicitly identified as the
   baseline in the three-run experiment log.
2. It uses the original, balanced loss weights (`lambda_cycle=10.0`,
   `lambda_identity=5.0`) and serves as the comparison point for both variants.
3. The lower-identity experiment (`2.5`) and lower-cycle experiment (`5.0`)
   have mixed validation reconstruction results and do not establish a
   clear, repeatable quality advantage.
4. Neither variant showed convincingly superior expression transformation in
   the recorded visual comparisons.
5. The baseline run had the complete epoch checkpoint sequence and evaluation
   artifacts needed for final reporting.

The epoch-100 training losses favored neither variant sufficiently to establish
translation quality. Baseline selection therefore should be understood as a
fixed final reference choice, not a claim that the variant experiments were
definitively outperformed.

## Held-out test metrics

The final held-out test metrics are recorded in
[`outputs/evaluation/test/grumpifycat_256_baseline/latest/summary.json`](../outputs/evaluation/test/grumpifycat_256_baseline/latest/summary.json)
and [`metrics.csv`](../outputs/evaluation/test/grumpifycat_256_baseline/latest/metrics.csv).
All six metrics are reported separately for each domain.

### Domain A: 10 test images

| Metric | Mean | Standard deviation |
|---|---:|---:|
| Cycle MAE | 0.081175283 | 0.027946267 |
| Cycle PSNR | 20.683519363 dB | 2.730420828 dB |
| Cycle SSIM | 0.797815561 | 0.064278759 |
| Identity MAE | 0.072030559 | 0.024097804 |
| Identity PSNR | 22.071834564 dB | 3.662595987 dB |
| Identity SSIM | 0.868652999 | 0.041010723 |

### Domain B: 22 test images

| Metric | Mean | Standard deviation |
|---|---:|---:|
| Cycle MAE | 0.047899369 | 0.019021709 |
| Cycle PSNR | 24.316358566 dB | 2.580965281 dB |
| Cycle SSIM | 0.815623283 | 0.065852486 |
| Identity MAE | 0.041005995 | 0.023855973 |
| Identity PSNR | 26.102821350 dB | 3.640622854 dB |
| Identity SSIM | 0.871018589 | 0.062562793 |

## Baseline validation vs test comparison

The baseline validation aggregates come from
[`outputs/evaluation/comparisons/validation/all_metrics.csv`](../outputs/evaluation/comparisons/validation/all_metrics.csv).
Counts and means/stdev were computed over eight Domain A validation images and
21 Domain B validation images.

| Domain | Metric | Validation mean | Test mean | Difference, test - validation |
|---|---|---:|---:|---:|
| A | Cycle MAE | 0.079439198 | 0.081175283 | +0.001736084 |
| A | Cycle PSNR | 21.441500000 dB | 20.683519363 dB | -0.757980637 dB |
| A | Cycle SSIM | 0.801891016 | 0.797815561 | -0.004075455 |
| A | Identity MAE | 0.085204423 | 0.072030559 | -0.013173864 |
| A | Identity PSNR | 21.544738250 dB | 22.071834564 dB | +0.527096314 dB |
| A | Identity SSIM | 0.865139056 | 0.868652999 | +0.003513943 |
| B | Cycle MAE | 0.048012866 | 0.047899369 | -0.000113497 |
| B | Cycle PSNR | 24.352356857 dB | 24.316358566 dB | -0.035998291 dB |
| B | Cycle SSIM | 0.824681962 | 0.815623283 | -0.009058679 |
| B | Identity MAE | 0.037443660 | 0.041005995 | +0.003562335 |
| B | Identity PSNR | 26.747400048 dB | 26.102821350 dB | -0.644578698 dB |
| B | Identity SSIM | 0.887228873 | 0.871018589 | -0.016210285 |

The largest observed test/validation shift is not consistent across every
metric: Domain A's cycle reconstruction mean was slightly worse on test, while
Domain A's identity metrics improved. Domain B remained close on cycle MAE,
PSNR, and SSIM but declined modestly on identity PSNR and SSIM and increased
slightly on identity MAE. Because the splits are small, these differences
should not be interpreted as statistically definitive generalization gains or
losses.

## Qualitative strengths

Recorded validation comparisons show several consistent strengths:

- The model changes the major visual appearance cues in both translation
  directions, including fur coloration, facial markings, and eye/nose color.
- Identity outputs closely preserve their source images in many examples,
  particularly in shape and pose.
- Reconstruction outputs retain recognizable source-cat structure, although
  some color and texture are altered.
- The baseline and variants both show broad target-style transfer rather than
  merely returning the input unchanged.

Visual comparison grids are available under
[`outputs/evaluation/comparisons/validation/`](../outputs/evaluation/comparisons/validation/)
and the baseline epoch-100 validation grid is in
[`outputs/grumpifycat_256_baseline/validation_samples/epoch_100.png`](../outputs/grumpifycat_256_baseline/validation_samples/epoch_100.png).

## Qualitative failure cases

The recorded comparisons reveal the following failures and limitations:

- **Incomplete expression transformation:** none of the three configurations
  convincingly turns one facial expression into the other on the monitored
  validation pair. Most of the learned change is appearance-related.
- **Hallucinated markings:** translated images may gain or rearrange white
  facial patches and dark fur regions that do not correspond to source
  geometry.
- **Geometric preservation rather than transformation:** the cats largely keep
  their original pose, face shape, and feature positions while changing color
  and local textures.
- **Artifacts and texture instability:** some outputs contain oversaturated
  areas, patchy coloration, uneven fur, or inconsistent eye/nose appearance,
  especially in difficult poses and backgrounds.
- **Loss of source-specific detail:** in several examples, identity or
  reconstruction is visually less faithful around whiskers, eyes, fur borders,
  or occluded regions.
- **No clear variant winner:** reducing the identity or cycle weight changes
  the output balance and artifacts, but no variant demonstrates a definitive
  qualitative improvement over the baseline.

## Limitations of MAE, PSNR, and SSIM

MAE, PSNR, and SSIM are useful for quantifying pixel-level and structural
differences, but they have important limitations for unpaired image
translation:

- **No paired target ground truth exists.** The cycle and identity metrics do
  not compare a translation with the ideal translated image of the same cat.
- **Cycle consistency rewards reconstruction, not realism.** A model can
  perfectly reconstruct or preserve the source while producing a poor or
  implausible target-domain image.
- **Identity consistency favors source/content preservation.** Identity MAE
  and SSIM can reward outputs that are close to the input, even when the
  target-domain appearance is not sufficiently transformed.
- **Pixel metrics ignore semantics.** MAE and PSNR are sensitive to small
  shifts and do not directly reward correctly changed markings or expression.
- **SSIM is better at structural similarity but still can miss realism,
  plausibility, or per-domain style.** A translated cat can have high SSIM
  while remaining visually wrong or exhibiting severe artifacts.
- **Small splits create unstable rankings.** Individual difficult images have
  a large effect on means and standard deviations.

## Limitations of facial expression transformation

The available model and data are not a reliable facial-expression system:

- Training is unpaired and does not provide explicit expression-paired
  supervision.
- Cycle consistency and identity losses encourage preservation, while the
  PatchGAN discriminator is primarily driven by local texture and domain
  plausibility.
- The dataset is too small and heterogeneous to robustly define fine-grained
  expressions or disentangle expression from breed, pose, fur, lighting, and
  background.
- A local PatchGAN may learn global color and markings but lacks a strong
  objective for coordinated facial-muscle motion.
- Expression labels, aligned expression pairs, landmarks, and human ratings
  are not present in the recorded evaluation outputs.

Accordingly, this project demonstrates appearance translation more strongly
than expression transformation.

## Final conclusions

The final baseline CycleGAN completed 100 epochs at 256 x 256 resolution and
was evaluated on held-out Domain A and Domain B test sets. It preserves
recognizable cat structure and applies substantial target-domain appearance
changes in both directions. Reconstruction and identity metrics show moderate
pixel-level fidelity, with generally better results for Domain B than Domain A.

The test metrics should be interpreted as reconstruction/consistency measures,
not as proof of translation realism or expression correctness. The baseline
does not convincingly transform facial expression and should not be presented
as a high-fidelity expression-editing model.

## Potential future improvements

- Add explicit human or automated visual-quality ratings for translation
  realism, source preservation, and expression change.
- Evaluate with perceptual or learned realism metrics, such as FID or KID,
  while keeping suitable domain sizes and reporting uncertainty.
- Add a held-out paired facial-expression set or expression annotations for
  direct supervised evaluation.
- Increase and balance dataset coverage across poses, breeds, expressions,
  lighting, occlusions, and backgrounds.
- Experiment with stronger global/context discriminators or a hierarchical
  discriminator that complements PatchGAN.
- Use facial landmarks or a lightweight expression-aware auxiliary loss.
- Consider attention or semantic masks for eyes, muzzle, and mouth so
  expression changes are spatially targeted.
- Compare checkpoints using a fixed, predeclared validation rubric instead of
  training loss or a small set of image grids alone.
- Run multiple seeds and report confidence intervals for metrics and visual
  preference ratings.
- Retain test-set isolation: fix all architecture, checkpoint, and
  hyperparameters before the final test evaluation.
