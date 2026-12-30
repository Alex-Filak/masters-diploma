# PROBE detail selection

Live inference uses Grid. Use `--crop-policy corners` to replay the original selector. The experiment changes only the 336 × 336 detail paired with the full frame on eligible large images. All detector weights, thresholds and stopping rules stay fixed.

## End-to-end classification

The first four metrics and early exits use the frozen threshold. The last column is a retrospective ranking comparison.

| Dataset | Policy | Accuracy | Recall | FPR | Precision | Early exits | Recall at ≤5% FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| Main | Corners | 77.10% | 60.48% | 4.48% | 93.73% | 30.79% | 62.26% |
| Main | Grid | 77.55% | 60.92% | 4.03% | 94.36% | 31.43% | 63.23% |
| Main | Heatmap | 77.40% | 60.68% | 4.08% | 94.28% | 31.41% | 62.99% |
| Balanced | Corners | 65.08% | 38.00% | 7.83% | 82.91% | 18.25% | 29.33% |
| Balanced | Grid | 65.42% | 38.67% | 7.83% | 83.15% | 18.75% | 30.00% |
| Balanced | Heatmap | 64.25% | 36.50% | 8.00% | 82.02% | 18.75% | 28.67% |
| External sources | Corners | 73.33% | 51.11% | 4.44% | 92.00% | 38.89% | 53.56% |
| External sources | Grid | 73.22% | 50.89% | 4.44% | 91.97% | 38.33% | 53.11% |
| External sources | Heatmap | 73.00% | 50.44% | 4.44% | 91.90% | 38.22% | 52.67% |
| Additional | Corners | 74.38% | 53.33% | 4.58% | 92.09% | 46.35% | 58.13% |
| Additional | Grid | 74.69% | 53.96% | 4.58% | 92.17% | 47.92% | 58.75% |
| Additional | Heatmap | 74.79% | 54.17% | 4.58% | 92.20% | 48.33% | 58.96% |
| Confirmation | Corners | 76.39% | 56.11% | 3.33% | 94.39% | 33.89% | 60.56% |
| Confirmation | Grid | 77.22% | 57.78% | 3.33% | 94.55% | 36.11% | 61.11% |
| Confirmation | Heatmap | 76.94% | 57.22% | 3.33% | 94.50% | 36.67% | 61.11% |

## Main test by task

Counts refer to detections and false alarms with the original threshold. Gains and losses compare the same fake images against the corner policy.

| Subset | Policy | Found | False alarms | Recall | FPR | Newly found | Newly missed |
|---|---|---:|---:|---:|---:|---:|---:|
| All local edits | Corners | 318/1014 | 39/727 | 31.36% | 5.36% | 0 | 0 |
| All local edits | Grid | 331/1014 | 39/727 | 32.64% | 5.36% | 16 | 3 |
| All local edits | Heatmap | 326/1014 | 39/727 | 32.15% | 5.36% | 19 | 11 |
| Eligible local edits | Corners | 27/211 | 0/79 | 12.80% | 0.00% | 0 | 0 |
| Eligible local edits | Grid | 40/211 | 0/79 | 18.96% | 0.00% | 16 | 3 |
| Eligible local edits | Heatmap | 35/211 | 0/79 | 16.59% | 0.00% | 19 | 11 |
| Generation | Corners | 932/1058 | 47/1188 | 88.09% | 3.96% | 0 | 0 |
| Generation | Grid | 930/1058 | 37/1188 | 87.90% | 3.11% | 5 | 7 |
| Generation | Heatmap | 929/1058 | 38/1188 | 87.81% | 3.20% | 9 | 12 |
| Face swap | Corners | 245/400 | 14/316 | 61.25% | 4.43% | 0 | 0 |
| Face swap | Grid | 245/400 | 14/316 | 61.25% | 4.43% | 0 | 0 |
| Face swap | Heatmap | 245/400 | 14/316 | 61.25% | 4.43% | 0 | 0 |

## Differences from corners on the main test

Percentage points with paired 95% bootstrap intervals. A positive FPR difference means more false alarms.

| Subset | Policy | Accuracy | Recall | FPR | Recall at ≤5% FPR |
|---|---|---:|---:|---:|---:|
| All | Grid | +0.45 [+0.15, +0.75] | +0.44 [+0.04, +0.88] | -0.45 [-0.88, -0.04] | +0.97 [-0.12, +3.27] |
| All | Heatmap | +0.30 [-0.06, +0.68] | +0.20 [-0.37, +0.81] | -0.40 [-0.83, +0.00] | +0.73 [-0.41, +2.88] |
| All local edits | Grid | +0.75 [+0.34, +1.18] | +1.28 [+0.59, +2.02] | +0.00 [+0.00, +0.00] | +1.28 [+0.10, +1.94] |
| All local edits | Heatmap | +0.46 [-0.17, +1.10] | +0.79 [-0.30, +1.90] | +0.00 [+0.00, +0.00] | +0.69 [-0.59, +1.81] |
| Eligible local edits | Grid | +4.48 [+2.07, +7.04] | +6.16 [+2.88, +9.62] | +0.00 [+0.00, +0.00] | -4.27 [-18.85, +7.88] |
| Eligible local edits | Heatmap | +2.76 [-1.09, +6.93] | +3.79 [-1.53, +9.52] | +0.00 [+0.00, +0.00] | +4.74 [-23.61, +11.68] |
| Generation | Grid | +0.36 [-0.18, +0.85] | -0.19 [-0.84, +0.47] | -0.84 [-1.65, -0.08] | +0.19 [-0.59, +1.56] |
| Generation | Heatmap | +0.27 [-0.36, +0.85] | -0.28 [-1.16, +0.58] | -0.76 [-1.59, +0.00] | +0.00 [-0.84, +1.83] |

## Coverage and cost

The coverage test uses 81 labelled edit masks. Timing covers crop selection on eligible main-test images. It excludes decoding and detector inference.

| Policy | Crops touching edit | Mean edit fraction | Mean CPU, ms | P95 CPU, ms | Extra CPU per main-test input, ms |
|---|---:|---:|---:|---:|---:|
| Corners | 26/81 | 12.90% | 8.12 | 9.53 | 0.00 |
| Grid | 48/81 | 27.11% | 75.07 | 228.55 | 24.46 |
| Heatmap | 53/81 | 35.24% | 40.63 | 115.90 | 11.87 |

[Experiment design](protocol.md) · [Raw metrics](quality.csv) · [Parity checks](parity.csv) · [Paired uncertainty](intervals.csv)
