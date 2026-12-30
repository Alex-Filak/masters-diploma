# Research audit · Selective execution of forensic experts

14 December 2026 · Review of the English and Russian drafts, the 19-slide briefings, the stage diagram, and the archived experiments on Nostradamus

## Editorial decision

Keep the paper. Frame it around a precise engineering question. **Can a CPU detector stop evaluating a heterogeneous ensemble while preserving its binary decision at a fixed threshold?** The existing experiments give a convincing answer on the evaluated images. The evidence for a generally superior social-media detector is much weaker.

**Findings that change the paper**

- A two-cutoff test on standardized PROBE evidence alone recovered 85.6% of the saved calls. The tighter estimator contributed the remaining 274 skipped calls.
- Giving OmniAID-DINO v2 the same face expert reduced the matched Recall lead from 9.75 to 1.17 points. The latter interval spans zero.
- On a separate 960-view benchmark the same threshold saved 28.08% of calls, with weaker detection quality. The execution result travels better than the quality claim in this comparison.
- A prospective test and a controlled runtime comparison are the two highest-priority additions.

A defensible title is **Decision-preserving early exit for CPU detection of AI-generated and manipulated images**.

Three comparisons answer different questions. Each needs its own reference.

| Question | Correct comparison | What the evidence supports |
|---|---|---|
| Is the detector useful? | Full scores against specialists, pairs and generalists on identical views | A large gain on face swaps, strong results on some generation sources, weak results on several edit sources |
| Does stopping preserve quality? | Early execution against exhaustive execution of exactly the same score, threshold and precision | Agreement on all 4,703 archived decisions and all 144 paired live decisions |
| Does the additional machinery pay for itself? | A simple safe exit, a logistic cascade and the full interval method under the same runtime conditions | Call counts are now available. The decisive comparison of elapsed time is still missing. |

I reviewed existing scores and timings, recomputed decisions, refitted the archived logistic baseline, fitted two-expert challengers, and checked split integrity. I collected no new images and ran no new live detector timing trials. All new comparisons below are retrospective.

## 1. The most important missing baseline

**The fusion equation itself makes many early decisions possible.** Let P be the standardized PROBE evidence, B the standardized joint score, and t the decision threshold. The implemented score is

    S = P + clip(B − P, −0.25, 1.50)

Therefore S always lies between P − 0.25 and P + 1.50. At the primary threshold t = 0.31470908, a positive verdict is certain when P > 0.56470908. A negative verdict is certain when P ≤ −1.18529092. Elsewhere a simple controller can run every remaining eligible expert. The replay used a small numerical guard at the boundaries. P depends on image statistics, the genuine reference bank and sometimes a second crop. These cutoffs do not apply to a raw PROBE probability.

I tested that simpler controller using the same fitted score and the same 4,703 inputs.

| Execution of the same ensemble | Early exits | Calls | Calls saved | Changed verdicts |
|---|---:|---:|---:|---:|
| All eligible experts | 0 | 11,182 | 0 | Reference |
| Simple bound after PROBE, then finish | 1,167 | 9,559 | 14.51% | 0 |
| Full score bounds after each expert | 1,441 | 9,285 | 16.96% | 0 |

The simple test recovers **85.6% of all saved calls**. The full method skips a further 274 SwinV2 calls after Effort, equivalent to 2.45 percentage points of exhaustive calls. This changes the interpretation of the estimator. At this operating point its more elaborate first-stage calculation did not find an additional exit. At a different threshold it can.

**Fix.** Put this ablation in the main paper. Time all three variants in the same process setup. Use the cheap bound first, then evaluate the tighter bound only if needed. If the second test brings little measured benefit, report the simple version as the practical choice and the extra 274 decisions as the incremental result.

### A second serious challenger

The existing common fusion grid has a logistic three-expert head with 61.93% Recall at matched FPR versus 62.06% for bounded fusion. The paired interval for logistic minus bounded is −1.86 to +1.08 percentage points. Neither superiority nor equivalence follows from that interval.

I implemented conservative early exits for that logistic head. Each missing expert contributes a piecewise linear function of a clipped logit, so its extrema occur at −12, 0 or 12. Minimizing calls on 427 validation views selected **Effort when eligible → SwinV2 → PROBE**.

| System | Frozen Recall | Frozen FPR | Matched Recall | Calls saved | PROBE calls |
|---|---:|---:|---:|---:|---:|
| Logistic cascade | 57.97% | 3.54% | 61.93% | 12.36% | 3,535 |
| Bounded cascade | 60.36% | 4.17% | 62.06% | 16.96% | 4,703 |

The two systems make different decisions. The logistic order saved 133 calls on validation versus 134 for the bounded order. Each stopping rule targets its own exhaustive reference. The logistic version uses 515 more total calls but skips 1,168 PROBE calls. This could reverse the speed ranking because PROBE can process two views. The logistic baseline also uses a different head-fitting recipe. To isolate clipping, a controlled comparison must hold the head fixed.

**Fix.** Benchmark both on the same images before claiming the fastest design. Separately, with the original joint head and normalization fixed, removing the correction limits and recalibrating gave 61.17% matched Recall versus 62.06% with limits. The evidence for clipping is strongest as a way to make stopping possible. Quantify its accuracy effect with paired uncertainty.

## 2. Why PROBE comes first

My earlier description went too far in calling PROBE a specialist for local edits. Its authors developed it for generalization across image generators. We selected it for the role of local-edit expert. Its ability to detect fully generated images is consistent with that original purpose. See [Cao et al., ICML 2026](https://proceedings.mlr.press/v306/cao26s.html).

The architecture also favors PROBE by construction. No tested priority could certify a verdict without PROBE on the common panel. The logistic result above shows that even the preferred first expert changes with the fusion function. The order study establishes a result conditional on the chosen fusion and operating point.

| Modified views | Flagged after PROBE | After Effort | After SwinV2 | Missed at any stage |
|---|---:|---:|---:|---:|
| WildRF posts | 607 | 30 | 224 | 31 |
| Frontier Instagram renditions | 23 | 0 | 43 | 100 |
| Face swaps | 9 | 212 | 24 | 155 |
| Local edits | 268 | 12 | 40 | 694 |

The headline of 630/1,058 generated images flagged after PROBE combines **68.0% on WildRF and 13.9% on Frontier**. WildRF supplies 607 of the 630. The cascade ultimately detects 96.5% and 39.8% respectively. The sources differ in generator, scene, acquisition and processing. These data cannot isolate a JPEG or platform effect.

**Fix.** Split the generation bar by source. Label the colors “last expert evaluated.” The 212 detections after Effort use the accumulated evidence. Assigning all 212 to Effort alone would overstate what the chart measures. Include the 34 false alarms and 57 missed positives that became final immediately after PROBE. The full ensemble made those same mistakes. This distinguishes safe computation from reliable detection.

## 3. What drives the competitor advantage?

At a single pooled empirical FPR near 5% for each model, both systems below flagged 111 of 2,231 genuine views. Keeping those thresholds unchanged gives the following decomposition.

| Positive family | Cascade detections | OmniAID-DINO v2 detections | Difference |
|---|---:|---:|---:|
| Generated | 940 | 949 | −9 |
| Face swap | 249 | 22 | +227 |
| Local edit | 345 | 322 | +23 |
| Total | 1,534 | 1,293 | +241 |

Face swaps account for **227 of 241 net additional detections**. This is a meaningful capability. It also makes the headline sensitive to the benchmark mix. The face-swap task is broader than OmniAID's primary image-generation scope. See the [OmniAID paper](https://proceedings.mlr.press/v306/guo26ag.html) and [released checkpoints](https://github.com/yunncheng/OmniAID).

I then removed entire panels, including their genuine controls, and recalculated the 5% operating point for each remaining comparison. These are separate retrospective comparisons. The intervals use 2,000 paired resamples of photo groups, recalculating the thresholds each time.

| Evaluation panel | Cascade | OmniAID-DINO v2 | Difference in points, 95% interval |
|---|---:|---:|---:|
| All tasks | 62.06% | 52.31% | +9.75 [7.17, 12.36] |
| Without the face-swap panel | 62.02% | 61.34% | +0.68 [−1.98, 3.39] |
| Generation alone | 89.13% | 90.93% | −1.80 [−3.94, −0.19] |
| Face swaps alone | 62.25% | 4.50% | +57.75 [45.48, 63.51] |
| Local edits alone | 32.15% | 24.16% | +7.99 [0.58, 14.54] |
| WildRF posts alone | 96.75% | 99.55% | −2.80 [−4.16, −1.59] |

These intervals condition on the tested sources. They do not account for model selection, future platforms or multiple exploratory comparisons.

### A stronger comparator I tested during this review

I gave both OmniAID variants the same Effort scores and face gate. For a common exploratory screen, I used 651 shared fitting views from 475 photo groups, 295 selection views from 209 groups, the same 103 genuine calibration views, and all 4,703 common test views. The reduced fitting set reflects archived competitor coverage. I selected among normalized maximum, normalized mean, logistic regression and a logistic/tree average using validation macro Recall at one pooled 5% cutoff, breaking ties by pooled Recall. Test labels did not choose the fusion rule. The original bounded model retains its larger reference pool and prior selection history.

| System | Selected fusion | Frozen Recall | Frozen FPR | Matched Recall |
|---|---|---:|---:|---:|
| SwinV2 + Effort | Logistic | 56.35% | 9.82% | 50.36% |
| PROBE + Effort | Maximum | 50.93% | 3.45% | 56.59% |
| OmniAID-CLIP v2 + Effort | Maximum | 44.58% | 3.94% | 48.26% |
| OmniAID-DINO v2 + Effort | Maximum | 63.67% | 7.04% | 60.88% |
| SwinV2 + Effort + PROBE | Logistic/tree average | 58.74% | 3.68% | 62.34% |
| Current cascade | Original bounded fusion | 60.36% | 4.17% | 62.06% |

Adding Effort narrows the matched advantage over OmniAID-DINO v2 to **1.17 points**. The paired 95% interval is **−1.27 to +3.55** points, conditional on the fitted systems. The pair has higher frozen Recall at a higher false-alarm rate. The evidence supports a competitive quality claim. It cannot establish superiority or non-inferiority within one point.

**Fix.** Put the augmented competitor in the main comparison and time it directly. A normalized maximum can exit early once either expert crosses its cutoff. Give that baseline this optimization too. Keep Venus as a stronger, more expensive reference. It reached 71.52% pooled matched Recall. On Frontier alone SwinV2 reached 60.84% versus 48.80% for our cascade. Also scope the draft's 57.6% “best pair” precisely to its original nine configurations. It does not cover the enlarged search.


## 4. Data independence and the risk of choosing a favorable benchmark

I screened 6,700 source-file records after collapsing repeated renditions within each main role. The checks covered fusion fitting, selection, common genuine calibration and common testing. No assigned photo ID, path, SHA-256 file digest or decoded RGB digest crossed roles. Normalizing the underlying numeric COCO IDs also found no cross-role matches. A low-frequency DCT screen with Hamming distance at most four flagged ten pairs across distinct IDs, all within test. Nine were RTFS pairs and one involved two DailyBench sources. Review those candidates and rerun the intervals with potential duplicate groups merged. For video-derived examples, cluster by the original video or actor pair where available.

The main weakness is **repeated use of the same benchmark to choose the research direction**. Several expert screens reuse the final images. The 4,703 views represent 3,285 source groups. The three sources excluded from fusion fitting have still been inspected during development. Pixel checks cannot certify identity separation, upstream pretraining provenance or an untouched test set.

**Fix.** Describe the current panel as a development benchmark with group-disjoint fitted components. Retain the specialist tables as exploratory screens. Freeze the implementation, hashes, thresholds, handling of missing faces, aggregation, baselines and primary metric before obtaining one new panel. Include both genuine and manipulated items from each collection channel. Group near duplicates, original photos, videos and repeated actor pairs before splitting. Record checkpoint overlaps as confirmed, excluded or unknown. Do not select sources based on which detector won there.

### A useful cross-check already available

I replayed the existing 960 JPEG Q90 views from Community Forensics–Eval, DeepfakeTIMIT HQ and PIPE with the **primary** threshold 0.31470908. The earlier order experiment used 0.29798873. Eight decisions and 21 routes change between cutoffs. The following comparison keeps the primary cutoff unchanged.

| Panel | Accuracy | Recall | FPR | Early exits | Calls saved | Disagreements with own exhaustive run |
|---|---:|---:|---:|---:|---:|---:|
| Common, 4,703 views | 77.18% | 60.36% | 4.17% | 30.64% | 16.96% | 0 |
| External, 960 views | 73.75% | 52.08% | 4.58% | 45.83% | 28.08% | 0 |

The validation-selected order took 1,742 of 2,422 eligible calls, the fewest of the six orders on that panel. The simple PROBE bound saved 625 of the 680 calls. This supports transfer of the execution mechanism. Differences in task mix and source difficulty prevent attributing the quality change to novelty alone. The earlier experiment already examined these 960 views. This is a retrospective replication. Retain their original 48-image timings under their original cutoff.

## 5. Thresholds, calibration and headline metrics

The common threshold uses 103 genuine views. At most five exceed it on calibration. Sampling those 103 views with replacement 10,000 times and holding the 4,703 evaluation views fixed gave a **2.51–11.83%** central 95% range for observed FPR and **52.55–70.51%** for Recall. This is a sensitivity experiment on a small calibration sample. It does not estimate uncertainty across future platforms.

| Operating point on the common panel | Cutoff | Recall | Observed FPR | Eligible calls saved |
|---|---:|---:|---:|---:|
| Frozen on 103 genuine calibration views | 0.314709 | 60.36% | 4.17% | 16.96% |
| Retrospective 5% budget | 0.261734 | 62.06% | 4.98% | 16.12% |
| Retrospective 1% budget | 0.741075 | 44.22% | 0.99% | 28.10% |

**Fix.** Pair 60.36% Recall with 16.96% savings in the abstract. Put 62.06% in a separate ranking comparison. A stopped execution usually returns a decision without computing the final continuous score. AUROC and threshold sweeps require complete scores or a separate replay for each threshold. The specialist tables also mix group-macro, family-specific and pooled operating points. Put the threshold population, weighting and calibration size in every table caption. Document which screening run used each calibration count. The face-swap screen uses 91 native controls while its quality test uses JPEG Q65. Show a matched-codec sensitivity check alongside the native-to-JPEG transfer result. Keep these screens separate from the common calibration of 103 genuine views.

For confirmation, use a much larger independently sourced genuine calibration pool and an independent negative test pool. For scale, roughly 1,825 independent genuine test observations give a normal-approximation 95% half-width of one percentage point around 5%. Correlated views increase the need. If the claim is a hard FPR limit, specify an upper confidence bound or tolerance rule in advance, and accept the associated loss of Recall.

Precision of 94.13% comes from a 52.56% positive panel. With the same conditional rates and a hypothetical 12% positive share, 1,000 images would yield about 72 true flags and 37 false alarms, or 66% precision. At 1% prevalence the estimate falls to 13%. These examples do not estimate social-media prevalence.

## 6. Local edits and input processing

At the frozen cutoff, Qwen supplies **162 of 320** correct local-edit detections from just 192 of 1,014 altered views. Removing that source as a sensitivity check leaves 158/822, or 19.2% Recall. Keep all sources in the primary table.

| Local-edit source | Detected / modified | False alarms / genuine |
|---|---:|---:|
| COCOGlide | 70 / 320 | 11 / 320 |
| TGIF2 FLUX-Fill | 1 / 120 | 1 / 120 |
| FLUX_Object | 50 / 192 | 5 / 96 |
| NanoBanana2 | 37 / 190 | 9 / 95 |
| Qwen-Image-Edit-2511 | 162 / 192 | 10 / 96 |

In TGIF2, 24 modified views already received a final negative verdict after PROBE. The full model agreed. Changing expert order cannot repair these misses while preserving the original decisions.

The second lower-right PROBE crop matters. Removing it and recalibrating reduced pooled matched Recall from 62.06% to 60.80%, and local-panel matched Recall from 32.15% to 27.02%. This demonstrates value over the one-view variant. The choice of corner still needs a control.

**Fix.** Compare center, four corners and a seeded location using exactly one extra crop, identical scale, the same eligibility gate and equal training effort. Select on validation only. Include a flip test and report per-source effects. Compare original, edited, unchanged re-export, inside-mask-only and outside-mask-only versions when available. Run this on the final base detector. A patch head trained with COCOGlide reached 50.3–52.8% matched Recall there, falling to 4.7–10.3% when COCOGlide was withheld. That is a warning about the separate head. It does not establish what the base cascade learned. [Inpainting Exchange](https://arxiv.org/abs/2602.00192) motivates the controls.

WildRF is collected post imagery. Frontier is a platform rendition. The face-swap and edit panels use controlled JPEG Q65 exports. Content, task and codec are partially confounded. For a platform-robustness claim, cross the same photos and edits with native, JPEG, WebP and actual platform exports. Apply every transformation equally to both labels, with all variants of a photo kept together.


## 7. What the timing experiment proves

The paired 144-photo study is stronger than the 24-input comparison. On four Ryzen 9 7950X threads, exhaustive and selective execution averaged 3.24 s and 2.77 s elapsed, respectively. CPU work was 9.51 and 8.26 core-seconds. The mean reductions are 14.5% elapsed and 13.1% CPU. Every one of the six counterbalanced blocks favored early exit in both measures. The reported bootstrap intervals are based on only six blocks.

I checked the individual timing traces. Among 107 requests that executed every eligible expert, the early-exit implementation still spent 6.66% less elapsed time in aggregate. Those requests account for 33.9% of the total elapsed difference. Sixteen followed a PROBE-only request within the block, and 21 fewer model loads occurred across those 107 requests. Keeping the last expert resident permits a real carry-over benefit. Scheduling and run variance can contribute too. These observations prevent a clean attribution of every saved millisecond to skipping inference on the current image.

| Resource | All eligible | Early exit | Reduction |
|---|---:|---:|---:|
| Expert invocations on 4,703 views | 11,182 | 9,285 | 16.96% |
| Network input views including extra crops and faces | 14,237 | 12,194 | 14.35% |
| Peak process RSS on the paired CPU study | 2.41 GiB | 2.29 GiB | About 5% |

PROBE consumes 6,996 views in either mode, since one invocation can batch a second crop. Different network inputs also cost different amounts. The much larger 4.40 to 2.27 GiB reduction came from a separate weight-residency experiment. That is a memory-management result. All three checkpoints still need storage.

The 24-input competitor benchmark used an unpacked, one-resident cascade at cutoff 0.297989. The main 144-photo experiment used prepacked Effort and cutoff 0.314709. Replaying the two cutoffs on the 24 timing inputs changed zero routes or verdicts, which limits this particular concern. The difference in loading strategy remains. Three of the 24 Venus requests took roughly 66–68 seconds, all in the generation panel. Check resolution, token count and preprocessing before generalizing its p95.

**Fix.** Time the same frozen candidates on the same images under both all-resident and one-resident conditions. Include model loads, per-expert time and input counts. Balance execution order within repeated blocks. Report cold start separately, then continuous feeds with fixed and shuffled order. Compare CPU work, wall time, process peak RSS and checkpoint bytes separately. Include a second CPU before making a general on-device speed claim. In the earlier mixed-precision pilot the Ryzen benefited and the i7 slowed down. Eighteen FP32 verdicts changed under mixed precision. Keep this as an independent optimization study.

## 8. Expert order and novelty

The validation-selected PROBE → Effort if eligible → SwinV2 order minimizes worst-case excess **calls** among the six fixed priorities over the three-family reweighting study. At the observed genuine share it trails the best priority for any one mixture by at most 1.55%, and saves at least 11.91% against exhaustive evaluation. With arbitrary genuine share those limits become 3.89% and 7.06%. At fixed prevalence but variable individual positive sources the first limit rises to 4.78%. Each calculation preserves the empirical within-group examples. None bounds unseen distributions, detection errors or elapsed time.

A perfect choice of order for each of the 4,703 images could save only 84 more calls under this fusion and stopping rule. The learned order cost about 0.51 ms per decision and needed 114 extra calls. Online policies did not reduce total calls in any of 30 simulated changing streams. The online version without exploration had lower **estimated** CPU cost in 16 of them. The case against a learned router rests on the limited benefit observed for this fusion, rather than a large cost of running the selector. The older online trial included a patch head and used different settings.

Scheduling classifiers by cost has a substantial history, including [Chen et al.](https://proceedings.mlr.press/v22/chen12c.html). [Woo and Lee](https://www.mdpi.com/2227-7390/14/13/2343) describe a deterministic residual-capacity test for boosted trees. These precedents narrow the novelty claim. A defensible contribution is the combination of bounded fusion across heterogeneous forensic networks, optional face inputs, and a measured comparison of simple and tighter decision bounds. Use “fixed-priority cascade with conditional execution” for the final architecture. Reserve learned routing for the alternatives that actually infer the next expert.

**Proof to include.** The clipped correction is monotone in each of P and B. Bound each pending logit and its positive part using the implemented clipping range. For logistic regression propagate the extrema according to coefficient signs. For each tree include every reachable branch and bound the attainable leaf values, then combine the bounds through the monotone link, averaging, context normalization and final correction. Stop positive only for a lower bound above t and negative for an upper bound at or below t. Specify absent-face handling, numerical margins and fallback to full evaluation for invalid inputs. I checked every eligible subset of expert outputs against the cached complete scores without finding a containment violation. The mathematical guarantee assumes valid bounds and consistent arithmetic. It does not certify the image label.

## 9. Recommended revision order

1. **Correct the claims now.** Lead with decision agreement, the 14.51% simple saving and the 16.96% total saving. Show frozen operating points separately from retrospective rankings. Split WildRF and Frontier in the stage chart. Put the different expert screens and earlier compression variants in the appendix.
2. **Run one decisive systems comparison.** Include exhaustive bounded fusion, the simple PROBE exit, the full interval cascade, the logistic cascade, OmniAID-DINO v2 + Effort, and the fast SwinV2 + Effort pair. Freeze each configuration on development. Measure actual end-to-end costs. Report any alternative that dominates the proposed design. Use repeated paired blocks and cluster uncertainty by original image or video. Set a practical margin before testing if claiming non-inferiority.
3. **Run a prospective confirmation.** Predeclare one pooled deployment operating point, family and source breakdowns, and an independently determined source mix. Include a genuinely different generator, a new swap source, an unseen local editor and matched genuine negatives. Aim for roughly 400 independent positives per family for a worst-case binomial half-width near five points. Power a paired superiority or non-inferiority test separately. Keep the final images out of architecture, expert and threshold selection.
4. **Defer new model training.** If the simple cascade wins on resources, make it the primary deployment path. If the logistic cascade wins, report the dependence of optimal scheduling on fusion. If the augmented OmniAID baseline wins, narrow the contribution to decision-preserving execution and demonstrate the same technique on that baseline where applicable.

Earlier OmniAID compression, JPEG preprocessing, patch-head, ranked-region, adaptive-order and large-model pilots answer useful but separate questions. They involved different calibration sets, image panels, hardware or model variants. They can motivate design choices. Combining their best quality, latency and memory figures into one operating point would describe a system that was never measured.

## Evidence and reproducibility

The main audit used the December drafts and briefing slides 1–19, including the later stage figure. Source records and rerunnable checks remain on Nostradamus under `~/Projects/deepfake-routing`. No raw image data were copied to this document's location.

| Relative path | What to check |
|---|---|
| `scripts/adaptive_image_router/ablation/review_20261213/` | Eight diagnostic scripts, including the new baselines |
| `results/adaptive-image-router/review-20261213/` | Tables, split audit, logs and reproduction instructions |
| `results/adaptive-image-router/ablation/base-fixed-pairs/` | Frozen thresholds, pair grid and six timing blocks |
| `results/adaptive-image-router/ablation/common-fusion-grid/` | Original common-grid comparison and paired intervals |
| `results/adaptive-image-router/ablation/order-stop-grid/mixture/` | All fixed priorities, distribution analysis and selector replays |
| `results/adaptive-image-router/region-scale/` | Transfer, no-edit, portrait and region diagnostics for other configurations |
