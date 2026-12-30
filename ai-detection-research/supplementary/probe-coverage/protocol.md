## Experiment design

Only the second input changes, and only if YuNet finds no faces, the shorter side is at least 336 px and the longer side is at least 672 px. The first input is the full image resized to 336 × 336. The second input is a native 336 × 336 crop. PROBE receives both in a single batch in the deployed design. The larger score goes into the frozen cascade. The selector never reads the dataset name, label, mask or PROBE scores. The medium-image diagonal rule and the face branch stay unchanged.

| Policy | How the second input is selected |
|---|---|
| Corner | The released research checkpoint ranks four corner windows. |
| Grid | The same ranker evaluates an evenly spaced grid including the center. Each axis uses the smallest odd number of positions sufficient to leave no gap. Every pixel belongs to at least one candidate. |
| Heatmap | A 7,077-parameter CNN produces a 24 × 24 edit map. Bilinear interpolation and separable moving sums score every valid 336 × 336 window at integer coordinates. The largest sum wins. |

The heatmap uses 22 image features from the original selector. The feature extractor limits the longer side to 672 px. The selected detail always comes from the full-resolution image. The CNN was trained on the original 828 source and edit pairs, with 120 validation pairs from 60 other source photographs. Training uses the original deterministic size and codec augmentations, 24 epochs, a weighted binary cross-entropy loss plus a soft Dice term, seed 9165. Validation mask loss selected epoch 19. Held-out detector results did not select the checkpoint.

### Which examples can change?

| Panel | All images | Eligible | Eligible local edits with a positive label |
|---|---:|---:|---:|
| Main test | 4,703 | 1,718 | 211 |
| Balanced evaluation | 1,200 | 287 | 75 |
| External sources | 900 | 41 | 21 |
| Additional sample | 960 | 149 | 0 |
| Confirmation sample | 360 | 72 | 0 |

These are five separate comparisons. The last two can change only through generation examples. The main test and other archived panels have been inspected during development. A new prospective test would be needed to confirm deployment claims. The source split, image encoding and preparation correspond to each original run.

### Reading the evidence

- [Mask overlap](masks.csv) measures what fraction of the labelled edit area lies inside the selected native crop. Masks are available for 81 eligible TGIF2-FLUX-Fill cases. A missed crop can still be detected from the resized overview.
- [Selection overhead](selectors.csv) includes feature extraction and ranking on decoded inputs, on one CPU thread. Twenty initial examples were excluded before timing 2,247 eligible inputs interleaved across panels. The selector order rotates. CPU and elapsed times are recorded separately. Other server jobs may affect measurements. No full CPU speedup is inferred from this timing.
- [Classification](quality.csv) uses the frozen research threshold 0.3147090803648728 for Accuracy, Recall, FPR, Precision and early-exit decisions. The separate matched Recall column re-estimates a threshold within each reported subset using the strict 5% false-positive budget. It is a ranking diagnostic. [PROBE alone](probe_only.csv) uses only that matched threshold.
- [Paired uncertainty](intervals.csv) uses 2,000 resamples of photo groups within each panel, with identical draws for all policies. The 95% intervals are exploratory. Failure to detect a drop does not establish non-inferiority.
- [Parity](parity.csv) checks the re-scored corner comparator against the archived inputs. Comparisons use the same FP32 PROBE implementation on all proposed views. Other expert outputs are held fixed. The early-exit logic is replayed with each policy's outputs and checked against its own full decision.

### Reproduction

The scripts are under `ai-detection-research/supplementary/probe-coverage` on Nostradamus. Run from the root of `~/Projects/deepfake-routing` under Slurm using `scripts/swin_face_head/expert_python.sh`. The image stage requires the research checkout, its source files and the existing model tree. Do not overwrite the original selector. Use an isolated output directory for a new run.

1. Run `train.py` with a new output checkpoint named `heat.npz` in the same experiment directory.
2. Run `choose.py`, followed by `diagnostics.py`. The dense search is checked against an explicit full-size integral image. Archived corner selections are checked where available.
3. Run `score.py` using the wrapper's `--gpu` option. Only distinct views are scored for the three policies.
4. Run `analyze.py` and `verify.py`. These can also be run in the numerical archive with its analysis dependencies. `verify.py` independently checks the saved metrics using only the Python standard library.
