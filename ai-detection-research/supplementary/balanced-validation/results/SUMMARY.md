# Balanced validation

Reanalysis of the frozen detectors. This is a new selection set from previously studied sources.
The 103 genuine calibration controls and all test panels stayed separate. Results are retrospective.
Validation inference used CPU (one thread) in FP32. Test results are based on the original archived scores.

Manifest SHA-256 `367830e3c8f4fd3e0cdd77ada577cd424014f0fb747b6a6b8015bb7d280736bd`. 600 pairs, 200 for each task.

Positive counts by model

- gpt-image-2 67
- nano-banana-2 67
- flux.2 66
- infoswap 99
- simswap 101
- FLUX_Object 50
- GPT-Image2 50
- NanoBanana2 50
- Step1X-Edit-v1p2 50
## Primary selection

One-view fusion. One shared cutoff per candidate permits at most 30 false positives among 600 genuine images.
Rank by mean Recall across tasks. Accuracy is shown separately. The two rankings can differ when scores tie at the cutoff.

| Subset | Fusion | Accuracy | Recall | FPR | Precision | TP | FP |
|---|---|---|---|---|---|---|---|
| SwinV2+Effort | blend | 60.00% | 25.00% | 5.00% | 83.33% | 150 | 30 |
| SwinV2+Effort | logistic | 58.92% | 22.83% | 5.00% | 82.04% | 137 | 30 |
| SwinV2+Effort+PROBE | logistic | 58.58% | 22.17% | 5.00% | 81.60% | 133 | 30 |
| SwinV2+Effort+PROBE | blend | 58.42% | 21.83% | 5.00% | 81.37% | 131 | 30 |
| SwinV2+Effort+PROBE | mean | 58.17% | 21.33% | 5.00% | 81.01% | 128 | 30 |
| SwinV2+Effort | mean | 57.75% | 20.50% | 5.00% | 80.39% | 123 | 30 |
| SwinV2+PROBE | mean | 56.50% | 18.00% | 5.00% | 78.26% | 108 | 30 |
| SwinV2 | single | 55.83% | 16.67% | 5.00% | 76.92% | 100 | 30 |
| Effort | single | 55.58% | 16.17% | 5.00% | 76.38% | 97 | 30 |
| SwinV2+PROBE | logistic | 55.42% | 15.83% | 5.00% | 76.00% | 95 | 30 |
| SwinV2+PROBE | blend | 55.08% | 15.17% | 5.00% | 75.21% | 91 | 30 |
| Effort+PROBE | blend | 54.50% | 14.00% | 5.00% | 73.68% | 84 | 30 |
| Effort+PROBE | logistic | 54.17% | 13.33% | 5.00% | 72.73% | 80 | 30 |
| Effort+PROBE | mean | 54.08% | 13.17% | 5.00% | 72.48% | 79 | 30 |
| PROBE | single | 50.17% | 5.33% | 5.00% | 51.61% | 32 | 30 |

Recall leader is SwinV2+Effort with blend. Accuracy leader is SwinV2+Effort with blend.

Execution order and stopping on the fixed bounded model with CNN-selected views.
P is PROBE, E is Effort, S is SwinV2. Effort requires a detected face. Each policy minimizes calls among settings with zero validation decision changes.

| Policy | Order | Calls | Early exits | Calls saved | Changed | Accuracy | Recall | FPR | Precision |
|---|---|---|---|---|---|---|---|---|---|
| bounded | PES | 2719 | 18.25% | 8.79% | 0 | 65.08% | 38.00% | 7.83% | 82.91% |
| confidence | ESP | 2785 | 8.17% | 6.57% | 0 | 65.08% | 38.00% | 7.83% | 82.91% |
| ridge | PES | 2929 | 3.67% | 1.74% | 0 | 65.08% | 38.00% | 7.83% | 82.91% |
| trees | ESP | 2824 | 13.08% | 5.27% | 0 | 65.08% | 38.00% | 7.83% | 82.91% |
| mlp | PES | 2850 | 10.83% | 4.39% | 0 | 65.08% | 38.00% | 7.83% | 82.91% |
| exhaustive | all | 2981 | 0.00% | 0.00% | 0 | 65.08% | 38.00% | 7.83% | 82.91% |
| anchor | P | 2782 | 13.00% | 6.68% | 0 | 65.08% | 38.00% | 7.83% | 82.91% |

## JPEG Q65 sensitivity on the same images

One-view fusion. One shared cutoff per candidate permits at most 30 false positives among 600 genuine images.
Rank by mean Recall across tasks. Accuracy is shown separately. The two rankings can differ when scores tie at the cutoff.

| Subset | Fusion | Accuracy | Recall | FPR | Precision | TP | FP |
|---|---|---|---|---|---|---|---|
| SwinV2+Effort | blend | 58.08% | 21.17% | 5.00% | 80.89% | 127 | 30 |
| SwinV2+Effort | logistic | 57.17% | 19.33% | 5.00% | 79.45% | 116 | 30 |
| SwinV2+Effort+PROBE | blend | 56.67% | 18.33% | 5.00% | 78.57% | 110 | 30 |
| SwinV2+Effort+PROBE | logistic | 56.17% | 17.33% | 5.00% | 77.61% | 104 | 30 |
| SwinV2+Effort+PROBE | mean | 55.92% | 16.83% | 5.00% | 77.10% | 101 | 30 |
| SwinV2+Effort | mean | 55.42% | 15.83% | 5.00% | 76.00% | 95 | 30 |
| Effort | single | 55.25% | 15.50% | 5.00% | 75.61% | 93 | 30 |
| SwinV2 | single | 54.17% | 13.33% | 5.00% | 72.73% | 80 | 30 |
| SwinV2+PROBE | mean | 54.08% | 13.17% | 5.00% | 72.48% | 79 | 30 |
| Effort+PROBE | logistic | 54.08% | 13.17% | 5.00% | 72.48% | 79 | 30 |
| Effort+PROBE | blend | 53.83% | 12.67% | 5.00% | 71.70% | 76 | 30 |
| Effort+PROBE | mean | 53.42% | 11.83% | 5.00% | 70.30% | 71 | 30 |
| SwinV2+PROBE | logistic | 53.00% | 11.00% | 5.00% | 68.75% | 66 | 30 |
| SwinV2+PROBE | blend | 52.67% | 10.33% | 5.00% | 67.39% | 62 | 30 |
| PROBE | single | 50.42% | 5.83% | 5.00% | 53.85% | 35 | 30 |

Recall leader is SwinV2+Effort with blend. Accuracy leader is SwinV2+Effort with blend.

Execution order and stopping on the fixed bounded model with CNN-selected views.
P is PROBE, E is Effort, S is SwinV2. Effort requires a detected face. Each policy minimizes calls among settings with zero validation decision changes.

| Policy | Order | Calls | Early exits | Calls saved | Changed | Accuracy | Recall | FPR | Precision |
|---|---|---|---|---|---|---|---|---|---|
| bounded | PES | 2762 | 15.00% | 7.38% | 0 | 60.75% | 29.00% | 7.50% | 79.45% |
| confidence | ESP | 2786 | 8.17% | 6.57% | 0 | 60.75% | 29.00% | 7.50% | 79.45% |
| ridge | PSE | 2905 | 5.17% | 2.58% | 0 | 60.75% | 29.00% | 7.50% | 79.45% |
| trees | ESP | 2716 | 22.17% | 8.92% | 0 | 60.75% | 29.00% | 7.50% | 79.45% |
| mlp | PES | 2776 | 16.58% | 6.91% | 0 | 60.75% | 29.00% | 7.50% | 79.45% |
| exhaustive | all | 2982 | 0.00% | 0.00% | 0 | 60.75% | 29.00% | 7.50% | 79.45% |
| anchor | P | 2826 | 9.67% | 5.23% | 0 | 60.75% | 29.00% | 7.50% | 79.45% |

## Paired validation uncertainty

Stratified bootstrap, 2,000 replicates. The two models in each comparison are fixed. Intervals are descriptive after selection.

| Contrast | Difference | 95% interval |
|---|---|---|
| Recall SwinV2+Effort blend minus SwinV2+Effort logistic | 0.0217 | [-0.0183, 0.0500] |
| Recall SwinV2+Effort+PROBE logistic minus SwinV2+Effort+PROBE blend | 0.0033 | [-0.0500, 0.0250] |
| Calls saved per image for PES versus EPS | 0.0358 | [0.0250, 0.0483] |

## Test after locking selection

One-view experts and fusion with the 103-image calibration thresholds.

| Subset | Fusion | Accuracy | Recall | FPR | Precision | Recall at 5% FPR |
|---|---|---|---|---|---|---|
| SwinV2+Effort | blend | 71.95% | 55.10% | 9.37% | 86.70% | 50.28% |
| SwinV2+Effort+PROBE | logistic | 76.42% | 59.75% | 5.11% | 92.83% | 59.67% |
| SwinV2+PROBE | mean | 73.12% | 56.31% | 8.25% | 88.32% | 48.58% |
| SwinV2 | single | 67.98% | 50.36% | 12.51% | 81.69% | 41.63% |
| Effort | single | 56.47% | 21.44% | 4.71% | 83.46% | 22.29% |
| Effort+PROBE | blend | 70.70% | 47.13% | 3.18% | 94.26% | 52.02% |
| PROBE | single | 67.30% | 40.82% | 3.36% | 93.08% | 45.31% |

The bounded model is a separate fixed decision function. All call reductions below use exhaustive evaluation of that same function as the denominator. They do not measure latency.
### primary, 4703 images

| Policy | Order | Calls | Early exits | Calls saved | Changed | Accuracy | Recall | FPR | Precision |
|---|---|---|---|---|---|---|---|---|---|
| bounded | PES | 9278 | 30.79% | 17.03% | 0 | 77.10% | 60.48% | 4.48% | 93.73% |
| confidence | ESP | 10871 | 3.32% | 2.78% | 11 | 76.91% | 60.07% | 4.44% | 93.75% |
| ridge | PES | 10755 | 7.23% | 3.82% | 2 | 77.06% | 60.40% | 4.48% | 93.72% |
| trees | ESP | 10893 | 6.15% | 2.58% | 4 | 77.10% | 60.40% | 4.39% | 93.84% |
| mlp | PES | 10565 | 13.01% | 5.52% | 11 | 76.91% | 60.07% | 4.44% | 93.75% |
| exhaustive | all | 11182 | 0.00% | 0.00% | 0 | 77.10% | 60.48% | 4.48% | 93.73% |
| anchor | P | 9552 | 24.96% | 14.58% | 0 | 77.10% | 60.48% | 4.48% | 93.73% |

### external, 960 images

| Policy | Order | Calls | Early exits | Calls saved | Changed | Accuracy | Recall | FPR | Precision |
|---|---|---|---|---|---|---|---|---|---|
| bounded | PES | 1737 | 46.35% | 28.28% | 0 | 74.38% | 53.33% | 4.58% | 92.09% |
| confidence | ESP | 2408 | 0.73% | 0.58% | 0 | 74.38% | 53.33% | 4.58% | 92.09% |
| ridge | PES | 2376 | 3.75% | 1.90% | 0 | 74.38% | 53.33% | 4.58% | 92.09% |
| trees | ESP | 2381 | 4.27% | 1.69% | 0 | 74.38% | 53.33% | 4.58% | 92.09% |
| mlp | PES | 2232 | 19.58% | 7.84% | 1 | 74.48% | 53.33% | 4.38% | 92.42% |
| exhaustive | all | 2422 | 0.00% | 0.00% | 0 | 74.38% | 53.33% | 4.58% | 92.09% |
| anchor | P | 1792 | 40.62% | 26.01% | 0 | 74.38% | 53.33% | 4.58% | 92.09% |

### new, 360 images

| Policy | Order | Calls | Early exits | Calls saved | Changed | Accuracy | Recall | FPR | Precision |
|---|---|---|---|---|---|---|---|---|---|
| bounded | PES | 739 | 33.89% | 17.61% | 0 | 76.39% | 56.11% | 3.33% | 94.39% |
| confidence | ESP | 843 | 7.50% | 6.02% | 0 | 76.39% | 56.11% | 3.33% | 94.39% |
| ridge | PES | 864 | 8.61% | 3.68% | 0 | 76.39% | 56.11% | 3.33% | 94.39% |
| trees | ESP | 867 | 8.33% | 3.34% | 0 | 76.39% | 56.11% | 3.33% | 94.39% |
| mlp | PES | 833 | 17.50% | 7.13% | 0 | 76.39% | 56.11% | 3.33% | 94.39% |
| exhaustive | all | 897 | 0.00% | 0.00% | 0 | 76.39% | 56.11% | 3.33% | 94.39% |
| anchor | P | 766 | 26.39% | 14.60% | 0 | 76.39% | 56.11% | 3.33% | 94.39% |

Cross-checks include archived calibrated results for all 15 fusion candidates and the deployed bounded order on all three panels.
The JPEG sensitivity run did not influence the locked selection.
