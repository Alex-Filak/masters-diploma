# Balanced validation and early exit

**The early-exit result held. The preferred combination of experts changed with the images and PROBE preprocessing.** The new set is useful for stress testing. It is a poor choice as the sole basis for selecting the architecture.

## What was rerun

The draw matched 600 genuine images with 600 positive images. Each of three tasks contributed 200 pairs. The audit screened 11,785 reference files in the training, prior validation, calibration, selector and test archives, excluding four near-duplicate candidates. The manifest was frozen before scoring. The audit covers the project's data splits. It cannot rule out use by the original authors in pretraining. Some source collections were explored earlier.

| Task | Source | Positive examples |
|---|---|---|
| Full generation | MLLMGen | GPT-Image-2 67, Nano Banana 2 67, FLUX.2 66 |
| Face swaps | DGM4 | InfoSwap 99, SimSwap 101 |
| Local edits | DailyBench | FLUX Object, GPT-Image2, NanoBanana2, Step1X, 50 each |

We ran the frozen detectors on one CPU thread in FP32. We used the original generation files and JPEG Q65 for face swaps and local edits, then repeated the comparison after also converting generation to Q65. The main and follow-up tests reuse archived scores. The earlier CPU timings and data splits remain unchanged.

## 1. Choosing a combination

One threshold per candidate allowed 30 false positives among 600 genuine images. Each candidate below used all 30. A single correct positive changes Recall by 0.167 percentage points and Accuracy by 0.083 points. The separate 103-image calibration set supplied operating thresholds for the main test.

| PROBE input | Experts and fusion | Accuracy | Recall | FPR | Precision |
|---|---|---:|---:|---:|---:|
| Unused | SwinV2 + Effort, logistic regression and boosting | 60.00% | 25.00% | 5.00% | 83.33% |
| Single view | All three, logistic regression | 58.58% | 22.17% | 5.00% | 81.60% |
| CNN-guided | Effort + PROBE, normalized mean | 63.42% | 31.83% | 5.00% | 86.43% |
| CNN-guided | All three, logistic regression | 63.08% | 31.17% | 5.00% | 86.18% |
| CNN-guided | All three, bounded fusion | 62.17% | 29.33% | 5.00% | 85.44% |

The first two rows belong to the original one-view selection experiment. SwinV2 + Effort led by 17 detections. In a paired bootstrap the 95% interval for the Recall difference was −1.0 to +6.5 percentage points. The exploratory guided comparison favored Effort + PROBE by four detections over logistic fusion with all three. Its interval was −4.3 to +6.8 points. Both intervals include zero. They are descriptive after selection. Each of 2,000 replicates resampled pairs within task and recomputed the common cutoff.

On the main test, the calibrated one-view pair reached 71.95% Accuracy and 9.37% FPR, versus 76.42% and 5.11% for the logistic trio. At a matched test FPR of at most 5%, their Recall values were 50.28% and 59.67%. These results show that validation rankings can reverse on a different mix of sources. The main test was previously examined. It cannot serve as a fresh model-selection set.

## 2. Early exit for the fixed bounded model

For each of five policies and six orders, selection minimized the number of expert calls with zero validation disagreements against exhaustive execution. Effort was eligible only when YuNet detected a face. The bounded policy chose **PROBE → Effort → SwinV2**. Its early exits preserved every full decision. Accuracy, Recall, FPR and Precision below use the frozen operating threshold. The five-percent calibration target can drift on new inputs.

| Panel | Early exits | Calls used / eligible | Calls saved | Changed | Accuracy | Recall | FPR | Precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Balanced validation | 219 / 1,200 | 2,719 / 2,981 | 8.79% | 0 | 65.08% | 38.00% | 7.83% | 82.91% |
| Main test | 1,448 / 4,703 | 9,278 / 11,182 | 17.03% | 0 | 77.10% | 60.48% | 4.48% | 93.73% |
| External | 445 / 960 | 1,737 / 2,422 | 28.28% | 0 | 74.38% | 53.33% | 4.58% | 92.09% |
| Additional | 122 / 360 | 739 / 897 | 17.61% | 0 | 76.39% | 56.11% | 3.33% | 94.39% |

The same order minimized bounded-policy calls in each validation task separately. It saved 10.40% on generation, 7.11% on face swaps and 9.45% on local edits. These percentages count expert invocations. They cannot establish latency savings, since a PROBE invocation can include two views and expert costs differ. On the primary test, the four other selected stopping policies changed between 2 and 11 decisions.

At the same 5% validation FPR used in Section 1, the guided bounded model detected 176 positives. At its frozen deployment threshold it detected 228 and raised 47 false alarms. This threshold difference accounts for the two Accuracy values reported for that model.

## 3. Why the ranking changed

Giving each task and class equal weight on the original 427 inputs kept three-expert logistic regression first, with 54.18% macro Recall. Changing the actual images changed the ranking. The experiment cannot isolate the effect of image dimensions from the effect of the generator or content.

**Size is a strong shortcut in the new validation set.** All 200 generated positives had a long side of at least 672 pixels, compared with 62 of their controls. All 200 genuine DailyBench images were 512 × 512. The 100 GPT-Image2 and NanoBanana2 edits were 1,024 × 1,024. The deployed PROBE preprocessing changes at a long side of 672 pixels.

An exploratory classifier that flagged images with a short side above 750 pixels reached 72.42% Accuracy at 5.00% FPR. On the main test, the identical rule reached 50.46% Accuracy at 47.42% FPR. This demonstrates a shortcut in the data. It does not show that the learned model used this shortcut. Restricting the comparison to 362 pairs on the same side of the 672-pixel boundary kept the same bounded order in first place, saving 7.68% of calls after equal weighting by task. This restriction also changes the mix of generators.

**Recommendation for the article.** Retain both validation experiments and label the new panel as a sensitivity analysis. Base the main efficiency claim on paired decisions from the same frozen model. For the next architecture comparison, match image dimensions and encoding distributions within each task and class, and reserve fresh sources for confirmation. Avoid claiming that three experts consistently outperform two.

## Reproduction

The [locked results](results/SUMMARY.md) give the original selection grid and the JPEG sensitivity run. [Fusion](results/validation-fusion.csv), [execution order](results/validation-orders.csv) and [test results](results/test-fusion.csv) contain the detailed metrics. [Weighting and view controls](results/sensitivity.csv), [size controls](results/size-control.csv), [paired intervals](results/paired-diagnostic.csv) and [order controls](results/order-control.csv) are follow-up analyses.

Run `python3 sensitivity.py` from this folder with the analysis dependencies installed to reproduce the additional controls. The numeric archive reproduced all 30 execution configurations on both validation variants and all three test panels. No private manifest, raw images or detector weights are included.
