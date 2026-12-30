# Choosing native crops with one shared CNN

The shared CNN can rank candidates on both smaller and larger images. On the main test, selecting two high-scoring crops with low overlap recovered four local edits net and reduced false alarms by one. Adding a third crop instead recovered five net with unchanged false alarms. Neither alternative consistently improved quality across sources. The default stays unchanged.

## Full-grid control and direct CPU measurements (slide 19)

The [five-strategy table](grid-comparison.csv) supersedes the earlier timing estimates for the presentation. All 500 eligible images are 512 × 512 pixels. A frame resized to 336 × 336 gives one view. For native crops the allowed origins are 0, 88 and 176 pixels along each axis. Their Cartesian product defines nine overlapping 336 × 336 windows. The union covers every pixel. The all-grid control bypasses the CNN and sends all nine crops to PROBE in one batch. The maximum over all per-view scores is used in each strategy. This isolates the selection rule and number of views. The released detector's non-overlapping tiling with a stride of 336 and mean logit pooling is a separate benchmark on slide 20. On a 512 × 512 image that rule yields just one upper-left tile.

We hold the cascade threshold and fusion model fixed. The panel includes 289 edited and 211 genuine images. Of 4,500 grid scores, 3,252 were available and [1,248 additional CPU scores](grid-fill-cpu.csv) completed the grid. The direct and bounded decisions are checked against an independent implementation. [Per-image scores](grid-predictions.csv) and [paired 95% intervals](grid-intervals.csv) use the original photo IDs.

[Timing](../pair_all_time.py) uses one CPU thread on a Ryzen 9 7950X, one resident FP32 model and the same 120 decoded inputs for all five methods. On each image the method order is randomized. The first 20 images are warm-ups. Mean and P95 are computed from the 50 edits and 50 genuine controls that follow. The timer starts before crop selection or resizing and stops after the PROBE maximum. It excludes decoding, face detection and downstream experts. These are elapsed times on the CPU, not total time for the cascade. We store thread CPU seconds separately. Per-image timing files are [whole frame](bench-whole.csv), [top two](bench-top2.csv), [selected pair](bench-diverse.csv), [top three](bench-top3.csv) and [all nine](bench-all9.csv).

Run the timing script and [grid completion](../pair_grid_fill.py) with the latter's argument set to `cpu` using the server environment. [The numeric replay](../pair_grid_compare.py) reads the results, checks all timed inputs against the saved scores, and calculates metrics. The historical comparison below retains the additional strategies.

## What changed

Only images without detected faces that fit a 336 × 336 window and have a long edge of 337–671 px enter this comparison. All grid variants rank the same positions with the same CNN weights as the large-image selector. A 512 × 512 example has nine possible windows. PROBE processes the selected views together and keeps their maximum. All other inputs, the cascade threshold (0.3147090803648728), fusion, and early-exit bounds stay fixed.

| Method | How the views are chosen |
|---|---|
| Current diagonal | Highest-ranked corner and its diagonal opposite. |
| Full frame + grid winner | Resized frame and best native grid crop. See the [earlier comparison](../medium/README.md). |
| Two highest scores | Two distinct grid positions with the highest CNN scores. |
| Winner + least overlap | Best crop and the highest-ranked crop among those with the least overlap with it. |
| Largest area, then CNN | Maximize the area of the union, breaking ties by the sum of the two predicted edit fractions. |
| Diverse pair | Maximize the product of the CNN weights multiplied by one minus the squared overlap fraction. |
| Optional third | Keep the current diagonal and include the highest-ranked grid crop if it is distinct. |

For the diverse pair, each weight is the sigmoid of the CNN score, trained to estimate the fraction of edited pixels. Overlap is the intersection area divided by the area of one 336 × 336 window. The pair objective is the determinant of their weighted mask Gram matrix. It has no fitted trade-off coefficient.

## Main test, 4,703 images

| Method | Accuracy | Recall | FPR | Precision | Recall at ≤5% FPR | Early exits | Expert calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| Current diagonal | 77.55% | 60.92% | 4.03% | 94.36% | 63.23% | 31.43% | 9,248 |
| Full frame + grid winner | 77.25% | 60.32% | 3.99% | 94.37% | 62.38% | 31.07% | 9,265 |
| Two highest scores | 77.46% | 60.72% | 3.99% | 94.40% | 62.82% | 31.24% | 9,257 |
| Winner + least overlap | 77.57% | 61.00% | 4.08% | 94.31% | 63.07% | 31.45% | 9,247 |
| Largest area, then CNN | 77.57% | 60.92% | 3.99% | 94.42% | 62.78% | 31.36% | 9,251 |
| Diverse pair | 77.65% | 61.08% | 3.99% | 94.43% | 62.94% | 31.45% | 9,247 |
| Optional third | 77.65% | 61.12% | 4.03% | 94.38% | 63.39% | 31.53% | 9,243 |

Only the column for Recall at ≤5% FPR uses a retrospective threshold. All other metrics use the frozen threshold. Bounded early exit reproduced every exhaustive binary decision within each policy. An expert call may contain more than one view.

## Affected local-edit examples on the main test

There are 289 edits (136 FLUX Object and 153 Qwen Image Edit) and 211 genuine controls. These counts exclude unaffected images. The 64 Nano Banana 2 inputs in this branch are all genuine controls. Coverage describes the spatial union of the native windows, averaged over this subset. It does not measure overlap with a ground-truth edit.

| Method | Detected | Recall | False alarms | FPR | Gained / lost vs current | Native coverage |
|---|---:|---:|---:|---:|---:|---:|
| Current diagonal | 171 | 59.17% | 20 | 9.48% | 0 / 0 | 76.4% |
| Full frame + grid winner | 156 | 53.98% | 19 | 9.00% | 6 / 21 | — |
| Two highest scores | 166 | 57.44% | 19 | 9.00% | 6 / 11 | 58.6% |
| Winner + least overlap | 173 | 59.86% | 21 | 9.95% | 5 / 3 | 73.3% |
| Largest area, then CNN | 171 | 59.17% | 19 | 9.00% | 5 / 5 | 76.4% |
| Diverse pair | 175 | 60.55% | 19 | 9.00% | 7 / 3 | 72.8% |
| Optional third | 176 | 60.90% | 20 | 9.48% | 5 / 0 | 79.0% |

## Do the gains transfer?

Each cell shows true detections / false alarms among eligible local-edit images. The two PIPE checks have different sample sizes but use the same source. The samples are retrospective. Avoid pooling them or treating these exploratory comparisons as independent replications.

| Sample | Edits / controls | Current | Diverse pair | Optional third |
|---|---:|---:|---:|---:|
| Main test | 289 / 211 | 171 / 20 | 175 / 19 | 176 / 20 |
| Balanced sample | 65 / 139 | 18 / 13 | 17 / 12 | 19 / 13 |
| External sources | 50 / 47 | 12 / 5 | 11 / 5 | 12 / 6 |
| Additional sample | 104 / 106 | 41 / 4 | 40 / 3 | 41 / 4 |
| Confirmation sample | 46 / 44 | 14 / 0 | 12 / 0 | 14 / 0 |

The following 95% intervals are in percentage points of Recall change against current, using 5,000 paired resamples of photo IDs. Results are descriptive and unadjusted for the number of strategies compared.

- Diverse pair on the main subset, +1.38 pp [-0.71, +3.61].
- Optional third on the main subset, +1.73 pp [+0.35, +3.41].

## CPU overhead

The original selector and tensor preparation took 8.24 ms on average on the 575 eligible inputs. The diverse pair took 16.80 ms. The grid timer includes the shared enumeration of candidate policies. The additional preparation averaged 1.05 ms across the 4,703 main test inputs. Both methods run two views in one PROBE batch.

The third view was distinct on 272 of 4,703 inputs (5.78%). On this subset, we timed the two methods on the same decoded images in randomized order on one Ryzen 9 7950X CPU thread. Each had 20 warm-ups, followed by 50 genuine and 50 modified images. Times cover selection, view preparation and PROBE inference. The model was already loaded.

| Seconds per affected image | Two views | Three views | Paired increase (95% interval) |
|---|---:|---:|---:|
| Elapsed time | 6.008 | 9.313 | +3.305 [+3.218, +3.386] |
| Thread CPU time | 5.988 | 9.282 | +3.294 [+3.208, +3.375] |

The estimated increase for PROBE across the full main-test mix was 0.192 s per image. This estimate weights the extra view by how often it was needed and includes selection on the remaining eligible images. Changes to downstream calls are shown separately. Total cascade latency was not remeasured.

## Reproduction

Use the server CPU wrapper from the research project root to run the [selection](../pair_choose.py), [missing-view inference](../pair_score.py), [timing](../pair_time.py) and [live checks](../pair_live.py). The server has the images and original weights. The ranking step is independent of PROBE and image labels. Identical windows and unchanged pairs reuse archived FP32 scores. For a fresh run, keep the old output files separate from the new ones.

The [replay](../pair_replay.py), [independent verification](../pair_check.py) and [report](../pair_report.py) use the saved numerical data alone. See [quality](quality.csv), [paired intervals](intervals.csv), [scores and expert counts](predictions.csv.gz) and [paired timings](paired-time.csv).

Live inference accepts `--crop-policy grid-diverse` or `--crop-policy grid-extra`. The current default is `grid`. Only the optional third policy can use three views.

## Earlier exploratory comparison of nine strategies

The [nine-strategy comparison](small-comparison.csv) uses the same 289 edits and 211 genuine controls, all without detected faces. The short edge is at least 336 px and the long edge is 337–671 px. The targets are the decisions of the complete cascade at its original threshold. No new threshold was selected on these images.

- **Center + CNN** always takes the central window and the highest-ranked of the eight other grid positions. This keeps both views distinct when the center ranks first.
- **CNN top 3** takes the top three distinct positions. Of the 500 third-ranked windows, 327 already had scores. [Additional FP32 inference](third-scores.csv) supplied the other 173.
- **Full frame + CNN** is the existing full-frame variant. The complete image is resized to 336 × 336 and the best grid crop uses native pixels.
- **Best diagonal** is the earlier maximum-area rule. On every eligible image the two opposite-corner pairs tie for the largest covered area. The sum of the two predicted edit fractions breaks the tie. The other diagonal strategy chooses the best single corner and its opposite.

[Preparation](selection-time.csv) is the measured mean elapsed time to rank, crop or resize, normalize and assemble the inputs on one Ryzen 9 7950X thread. All strategies used the same decoded inputs in randomized order, 20 warm-ups, then 50 edited and 50 genuine images. Face detection and image decoding are excluded.

The PROBE column estimates the mean time per image including preparation. It uses the two- and three-view [paired single-thread benchmarks](paired-time.csv) above. Each row weights those two means by the fraction of two- and three-view batches among the 500 images. The optional third crop was used 227 times. Preparation is already included in the paired measurements. Adding the preparation column a second time would double count it. The estimate assumes comparable inference costs at fixed batch size. It does not measure end-to-end cascade latency or resolve small differences between methods with the same number of inputs.

To reproduce the new rows, run [additional scoring](../pair_third.py) and [input timing](../pair_prep.py) on the server, then [compare the strategies](../pair_compare.py) with the archived numerical inputs. The comparison checks the seven original methods against the earlier predictions, verifies the two new ones by independent tree traversal, and checks that every early-exit decision matches the exhaustive decision. [Per-image scores](small-predictions.csv) use the example IDs of the main panel.
