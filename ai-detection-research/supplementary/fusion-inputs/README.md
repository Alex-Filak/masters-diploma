# Which inputs does the fusion model need?

The experiment uses one PROBE view per image, the original expert predictions and the same photo-level partition in all runs. The three experts stay frozen. Each run refits the fusion models on 2,189 inputs and compares the same candidate methods on 427 validation inputs. The operating threshold uses 103 separate genuine images. The final comparison uses the same 4,703 test images.

| Variant | Inputs to the learned fusion models |
|---|---|
| `original` | Expert scores, face count and six frame statistics |
| `count` | Expert scores and face count |
| `scores` | Expert scores alone |

YuNet determines whether Effort runs in all three variants. When no face is found, the two derived Effort features are zero. With two faces, Effort contributes the larger score. The learned models receive a clipped logit and its positive part for each score. The `scores` variant has six derived inputs for three experts. All six come from expert outputs. Face count is excluded as a separate variable. The zero pattern can still reveal that Effort was skipped.

## Holding the fusion method fixed

The table uses all three experts and the arithmetic mean of the logistic regression and gradient boosting predictions. Each row has its own calibration threshold. R@5 uses a separate diagnostic threshold on the pooled test at FPR ≤ 5%.

| Inputs | Accuracy | Recall | FPR | Precision | R@5 |
|---|---:|---:|---:|---:|---:|
| Original | 76.38% | 60.15% | 5.65% | 92.19% | 59.39% |
| Scores and face count | 76.40% | 60.19% | 5.65% | 92.19% | 58.62% |
| Scores alone | 76.31% | 60.07% | 5.69% | 92.12% | 58.41% |

The input ablation estimates sensitivity to explicit frame statistics. The test data were used during development. Expert scores can still encode dataset cues. A claim about performance on unseen sources requires separate evidence.

## Choosing the fusion method

For each expert subset we rank methods by Macro Recall, with each task weighted equally. Pooled Recall breaks ties, followed by the simpler method. All 12 combinations on the validation slide made 10 false positive decisions among 205 genuine images. The top validation Accuracy and Macro Recall coincide in each row. For SwinV2 and Effort, logistic regression ties the blend on both criteria and is retained.

The original three-expert baseline selected logistic regression. Its test Accuracy was 76.42%, with R@5 of 59.67%. The new baseline selected the blend. It correctly classified 297 of 427 validation inputs. Its test Accuracy was 76.31%, with R@5 of 58.41%. The strongest selected pair by test R@5 was SwinV2 and PROBE at 51.42%.

Slides 15–17 and the first row of slide 26 show the `scores` variant. The manuscript and notebook 02 retain the original baseline. The final bounded cascade still uses the six frame statistics and the face count. Its full and early-exit runs are compared with identical inputs and parameters.

## Reproduce

From the research package root, use the analysis environment and run

    python3 supplementary/fusion-inputs/run.py

The script checks the original validation and test tables before exporting three files.

- [validation.csv](validation.csv) contains the validation metrics and cutoffs for each candidate.
- [test.csv](test.csv) contains results for every candidate on each task and on the pooled test.
- [selected.csv](selected.csv) contains the validation-selected method for each expert subset.

The `example` column is the fused score for the fixed two-face DGM4 example on slide 15. It is repeated in every panel of the same model for reference. It is never used for selection.

