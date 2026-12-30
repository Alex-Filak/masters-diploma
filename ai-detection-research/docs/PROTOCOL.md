# Protocol and data dictionary

## Which data answer which question?

| Experiment | Inputs | How to read the results |
|---|---|---|
| Expert screening | 2,246 generation, 1,352 face-swap and 1,741 local-edit inputs, in 2 / 8 / 5 evaluation groups | Native input files. Calibrate each detector on 200 genuine examples per task. A group can be a dataset or one manipulation method within it. Controls can be reused across groups. |
| Fusion and early exit | 2,189 fit views (769 photo IDs), 427 validation (255), 103 genuine calibration (103), 4,703 test (3,285) | Repeated views of a photo share an ID. The main test contains 2,472 positives and 2,231 genuine inputs. |
| Additional sample | 960 inputs from Community Forensics, DeepfakeTIMIT HQ and PIPE | 160 genuine and 160 modified per task. |
| Confirmation sample | 360 inputs from Community Forensics, DGM4 and PIPE | 60 genuine and 60 modified per task. |

The ensemble split keeps all versions of a source photo together. The 255 validation groups contribute 205 genuine and 222 generated or edited images. We used those 427 images to compare fusion methods and expert orders. The 103 genuine calibration images serve a separate purpose of setting decision thresholds.

The mixed test uses 2,246 generation inputs from WildRF and Frontier Instagram, 716 face-swap inputs from DGM4 and RTFS-10K, and 1,741 local-edit inputs from COCOGlide, TGIF2 and DailyBench. The face-swap and local-edit branches here use JPEG Q65. The two additional samples use the supplied JPEG Q90 files, labeled `native` in the view column. Some sources recur across experiments. The main test was used throughout research development. Treat this as a retrospective evaluation.

## Thresholds

The positive class is a generated or modified input. Recall is the fraction of positives flagged. FPR is the fraction of genuine inputs flagged. Precision is the fraction of flags that are correct. Accuracy is the fraction of all correct decisions.

- The fixed operating point flags scores strictly greater than the calibrated threshold. A 5% calibration target permits a different FPR on new data. Native screening pools fixed metrics for generation and edits and averages group metrics for swaps.
- Matched Recall at 5% FPR uses genuine test scores to set a diagnostic threshold in each comparison group. Native screening averages these group Recalls equally. This diagnostic cannot be used to predict the threshold of a deployed model.
- The one-view fusion experiment calibrates each selected method on 103 controls. The final bounded cascade keeps the historical research threshold 0.3147090803648728 from the fixed-pair policy, before CNN view selection. The demo profile uses 0.2979887311132222. Neither profile refits on the file being analyzed.

## What runs on a photo?

1. Correct EXIF orientation, decode RGB, compute six inexpensive visual features and use YuNet to find up to two faces. Preserve the full frame. Face boxes are expanded and clipped to the image.
2. Run PROBE. Multiple views require no detected faces, a short edge of at least 336 px and a long edge above 336 px. PROBE scores the selected inputs in one batch and keeps the largest score.
   - Long edge 337–671 px. By default, a CNN ranks the four native 336 × 336 corner crops. Use the highest-ranked crop and its diagonal opposite.
   - Two [experimental alternatives](../supplementary/probe-coverage/pairs/README.md) run that same CNN over the full grid on the 337–671 px branch. With `grid-diverse`, select two high-scoring crops with an overlap penalty. With `grid-extra`, include the highest-scoring grid crop alongside the original diagonal. Deduplicate identical positions. This yields either two or three views.
   - Long edge ≥672 px. Use the full image resized to 336 × 336 and the highest-ranked native crop. The live CNN ranks a grid spanning both edges and the center. For each axis of length D, take the smallest odd integer ≥ ceil(D / 336) and space this many crop starts evenly from 0 to D − 336, rounded to the nearest pixel. The 1024 × 1024 example has 25 candidates. Only one goes to PROBE alongside the full frame. Coverage of the candidate set does not guarantee that the chosen crop intersects an actual edit.
   - For all other inputs use a single view. Resize large frames and take the top-left window on smaller ones, repeating pixels if necessary.
   - The archived variant (`--crop-policy corners`) ranks only four corners on large images. The [paired comparison](../supplementary/probe-coverage/README.md) keeps the medium-size rule, thresholds, fusion and early-exit controller fixed.
3. If the decision remains open and faces were found, Effort scores up to two face crops in one call. Keep the maximum. If still needed, SwinV2 processes the full image. Only one large expert is retained at a time.
4. After each call compute lower and upper evidence bounds. Separate fusion heads for images with and without faces average logistic regression and boosted trees. Inputs include visual features, face count, clipped expert logits and their positive parts. Scores are normalized using 96 neighbors among 600 genuine reference inputs plus global reference statistics. Joint evidence may move PROBE evidence down by at most 0.25 or up by at most 1.50.

An unobserved logit spans [−12, 12] and its positive part spans [0, 12]. The implementation propagates coefficient bounds and the reachable leaf extrema of each tree. If the lower bound is above the threshold, flag the image. If the upper bound is at or below it, return a negative decision. Otherwise ask the next eligible expert. Dataset, generator, label and filename never enter this decision.

## Numerical files under results/

| Directory | Contents |
|---|---|
| `screening/` | Calibration and test scores, group metrics, CPU latencies. One CPU thread, 10 genuine and 10 modified warm-ups, then 50 genuine and 50 modified measured inputs. |
| `fusion/` | Split counts, per-view inputs, training folds and one-view model selection. |
| `probe/` | Selector training curve, scores and timings, plus the paired comparison with full tiling. |
| `cascade/` | Main, additional and confirmation inputs, saved controller outputs, validation and test grids, per-panel summaries, group mixtures and live regression checks. |
| `runtime/` | Full versus early timings on 36 paired inputs and separate competitor runs on 24 inputs. Both used four CPU threads. |

In the cascade inputs, `photo` groups related views, `example_id` indexes a row within one panel and `label` is 1 for a positive. Scores `swinv2`, `effort`, `probe` are the frozen expert outputs. `expected_score` is archived full evidence. Corner columns are populated only when relevant. In replay masks, SwinV2 = 1, Effort = 2 and PROBE = 4. In order strings the corresponding letters are S, E and P. `saved` is the fraction of all eligible calls skipped. `early` is the fraction of inputs skipping at least one eligible call. `changed` counts decisions differing from the full comparator.
