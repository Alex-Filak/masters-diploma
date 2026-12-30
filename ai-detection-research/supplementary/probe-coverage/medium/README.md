# Should smaller images also use a full frame and one selected detail?

Keep the two native crops for the 337–671 px branch. In the main test, switching to a resized frame and a grid-selected crop lost 15 local edits net and prevented one false alarm. Early exits decreased. The proposal remains an experiment.

The comparison uses the same images and the frozen research threshold (0.3147090803648728). Only images without detected faces, with both sides ≥336 px and a long side of 337–671 px, can change. On these images both methods call PROBE once with a batch of two views and take the higher score.

- **Current** — the CNN ranks four native corner crops. PROBE sees the winner and its diagonal opposite.
- **Unified** — PROBE sees the resized image and one native crop selected over the grid. Images of 512 × 512 px have nine candidates.
- **Control** — the resized image and the original winning corner. This isolates the effect of replacing the opposite native crop with the overview, keeping the winning crop fixed.

For larger eligible images both versions use the current grid policy. Face routing, other experts, fusion, thresholds and stopping rules stay fixed. All metrics refer to the end-to-end cascade. Expert scores are cached where possible.

## Main test, 4,703 images

| Policy | Accuracy | Recall | FPR | Precision | Recall at ≤5% FPR | Early exits | Expert calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| Current | 77.55% | 60.92% | 4.03% | 94.36% | 63.23% | 31.43% | 9,248 |
| Control | 77.33% | 60.44% | 3.94% | 94.44% | 62.66% | 31.07% | 9,265 |
| Unified | 77.25% | 60.32% | 3.99% | 94.37% | 62.38% | 31.07% | 9,265 |

Recall at ≤5% FPR uses a retrospective test threshold for each policy. All other columns use the frozen threshold. The bounded early decisions match each policy’s exhaustive binary decisions.

## Local edits in the affected branch

| Main test policy | Detected / 289 | Recall | False alarms / 211 | FPR |
|---|---:|---:|---:|---:|
| Current | 171 | 59.17% | 20 | 9.48% |
| Control | 159 | 55.02% | 18 | 8.53% |
| Unified | 156 | 53.98% | 19 | 9.00% |

Of the 289 changed-branch positives, 136 come from FLUX Object and 153 from Qwen Image Edit. The 64 Nano Banana 2 examples in this branch are all genuine controls. The unified rule recovered 6 missed edits and lost 21. Replacing just the opposite crop accounts for 12 of the 15 net losses in the sequential comparison. This contrast changes both coverage and resolution, so it cannot identify resizing alone as the cause.

## Paired checks on the five samples

Arrows show current → unified. Accuracy and Recall use the whole sample. Local Recall uses all positive local edits on that sample. The final column is the 95% interval for the change in local Recall in percentage points, from 5,000 paired resamples of photo IDs.

| Sample | Images | Affected | Accuracy | Recall | Local Recall | Local Recall Δ, 95% interval (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Main test | 4703 | 575 | 77.55% → 77.25% | 60.92% → 60.32% | 32.64% → 31.16% | [-2.56, -0.49] |
| Balanced sample | 1200 | 296 | 65.42% → 65.08% | 38.67% → 38.17% | 33.50% → 32.00% | [-4.00, +0.50] |
| External sources | 900 | 97 | 73.22% → 73.00% | 50.89% → 50.44% | 15.33% → 14.00% | [-3.33, +0.00] |
| Additional sample | 960 | 268 | 74.69% → 72.92% | 53.96% → 50.62% | 31.87% → 21.88% | [-15.00, -5.62] |
| Confirmation sample | 360 | 102 | 77.22% → 75.56% | 57.78% → 54.44% | 26.67% → 16.67% | [-20.00, -1.67] |

This is a retrospective check. The samples have different class mixtures and may share sources. Report them separately. Both the additional and confirmation samples use PIPE local edits.

## Compute and reproduction

On one CPU thread after 20 warm-ups, mean input preparation increased from 9.69 ms to 21.24 ms on 575 affected images. This averages +1.41 ms across all 4,703 images before expert execution. The unified version required 17 extra expert calls. Full wall-clock inference was not remeasured.

1. Run [time_medium.py](../time_medium.py) for preparation times. Run [medium_score.py](../medium_score.py) with the server CPU wrapper for the changed inputs. Matching whole-frame scores, corners and exact centers at 512 × 512 are reused on the main, additional and confirmation samples with FP32 spot checks. All other views are scored on CPU. Keep the score files for replay. To rescore, use a fresh output directory.
2. Run [medium_analyze.py](../medium_analyze.py) to regenerate [metrics](quality.csv), [paired intervals](intervals.csv) and [individual decisions](predictions.csv.gz) from the expert outputs.
3. Run [medium_check.py](../medium_check.py) to compare the changed examples to an independent evaluation of the frozen fusion heads. Run [medium_report.py](../medium_report.py) to rebuild this summary.
