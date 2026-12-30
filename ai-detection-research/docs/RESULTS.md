# Results and verification

The main comparison uses exactly the same learned components, preprocessing and decision threshold for both runs. The full model asks every eligible expert. Early exit stops once the remaining scores cannot change the binary answer.

## Operating point

| Test sample | Inputs | Accuracy | Recall | FPR | Precision | Calls used / eligible | Exited early | Changed decisions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Main | 4,703 | 77.10% | 60.48% | 4.48% | 93.73% | 9,278 / 11,182 | 30.79% | 0 |
| Additional | 960 | 74.38% | 53.33% | 4.58% | 92.09% | 1,737 / 2,422 | 46.35% | 0 |
| Confirmation | 360 | 76.39% | 56.11% | 3.33% | 94.39% | 739 / 897 | 33.89% | 0 |

See the [per-panel records](../results/cascade/panels.csv). The research threshold was frozen before evaluating these samples. Precision depends on how common positive examples are. The samples do not measure that frequency in a live feed.

Of the 4,703 main inputs, 1,174 stopped after PROBE and another 274 after Effort. The cascade avoided **1,904 calls (17.03%)**. An early stop can save one or two calls. Skipping Effort when no face is found is already part of both baselines.

## How much time was saved?

The four-thread, 36-input paired comparison on a Ryzen 9 7950X measured 4.054 s per input for the full model and 3.721 s with early exit, an **8.2% reduction in mean wall time**. Mean process CPU time fell from 12.26 to 11.28 CPU-seconds. Different experts have different costs. Hardware, threading, warm-up, input mix and checkpoint loading all affect elapsed time. The 24-input competitor benchmark is a separate measurement. See [notebook 06](../notebooks/06_cpu_and_competitors.ipynb).

For PROBE alone on the native local-edit panel, CNN-guided views reached 40.8% mean group Recall at 5% FPR, compared with 34.8% for all tiles. Mean one-thread time fell from 7.900 s to 5.276 s on the 100 timed inputs. The result varied considerably by source. See [source breakdown](../results/probe/comparison.json). These are separate from the mixed cascade results.

## What was rerun for this package?

- Recomputed metrics for 25 native configurations and refitted the single-view fusion candidates from cached predictions. Checked the fitted final heads against the exported model.
- Replayed all six expert orders and five stopping methods on the main test. Alternative learned controllers use saved intermediate outputs. The bounded method recomputes intervals directly.
- Recomputed full scores on all 6,023 inputs. Maximum absolute error against the saved scores was below 5 × 10⁻¹⁵. Full and bounded decisions matched for every tested order.
- Compared the new CPU implementation with the original code on [13 selected images](../results/cascade/live-check.csv), covering all five local-edit groups and paths with one, two or three calls. The individual expert scores matched. The largest full-score difference was below 5 × 10⁻¹⁶. These are engineering checks on selected cases.
- Trained the selector again on the server cache with 828 training pairs and 120 validation pairs. The best validation epoch was 15 of 32. Every saved parameter matched.
- Built and installed a wheel outside the original working tree, ran the seven regression tests, executed each notebook in a fresh kernel and exercised the image CLI with real checkpoints.

The full image benchmark and the original timing campaigns were not repeated during packaging. The portable copy contains the numerical evidence for reanalysis. This validation checks reproducibility of the archived pipeline. It cannot establish performance on a new platform or previously unseen modification methods.
