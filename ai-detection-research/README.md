# CPU image forensics with bounded early exit

**[Continue the paper and slides on another machine](publication/README.md)** · [Russian slides](publication/presentation/briefing-ru.pdf) · [English slides](publication/presentation/briefing-en.pdf)

Can a detector skip expensive calls while preserving the decision it would have made after running every eligible expert?

On the main test, the original four-corner cascade used **9,278 of 11,182 eligible calls**. It stopped early on **1,448 of 4,703 inputs** and reproduced every binary decision of the full bounded ensemble. The paired CPU run measured a smaller reduction in elapsed time, from 4.05 to 3.72 seconds per image on average. These results belong to a particular test mix and hardware configuration.

**Start with [04 · Early exit](notebooks/04_early_exit.ipynb)** to follow a single decision. Start with notebook 01 to follow the paper. All notebooks include executed outputs. [Verification and results](docs/RESULTS.md) summarizes the scope, limits and checks.

## Reproduce the analysis

Run these commands from this directory with Python 3.13 to match the server environment. The notebooks use cached predictions and small fitted parameters. No raw photos, large checkpoints or GPU are required.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints-analysis.txt -e '.[analysis,lab]'
python tools/check_results.py
python -m unittest discover -s tests -v
jupyter lab notebooks
```

Use the [recorded versions](constraints-analysis.txt) for exact replay. A check with pandas 2.3.3 gave one score mismatch on the 4,703-image panel. With the recorded versions, all three panels matched the archive within the test tolerance. To test all notebooks in fresh kernels, run `python tools/run_notebooks.py`. Add `--write` to refresh the stored outputs.

| Notebook | Question | Briefing |
|---|---|---|
| [01 · Expert selection](notebooks/01_expert_selection.ipynb) | How do 25 configurations trade off Recall and CPU latency? | 4–7, 10–13 |
| [02 · Fusion](notebooks/02_fusion.ipynb) | How much does each specialist add, and how should scores be combined? | 8, 14–17 |
| [03 · PROBE](notebooks/03_probe_views.ipynb) | How do all tiles and the guided views compare? | 18–20 |
| [04 · Early exit](notebooks/04_early_exit.ipynb) | Which of 30 order and controller combinations save calls? | 21–26, 31 |
| [05 · Generalization](notebooks/05_generalization.ipynb) | What happens on two other samples and under reweighting? | 27, 32 |
| [06 · CPU and competitors](notebooks/06_cpu_and_competitors.ipynb) | How do measured latency, memory and quality compare? | 28–30 |

Slides 15–17 and the first row of slide 26 use a [fusion model trained only on expert scores](supplementary/fusion-inputs/README.md). Notebook 02 and the article describe the original baseline with seven auxiliary inputs. Slides 18–19 show the [shared CNN experiment and alternatives](supplementary/probe-coverage/pairs/README.md). The benchmarks from slide 20 onward and the six notebooks retain the four-corner results.

## Run the final detector

The library under [src/ai_cascade](src/ai_cascade) runs independently of the experiment scripts. It needs seven checkpoint and configuration files totaling 3.21 GB in a separate weights directory. [Weights and server recipes](docs/SERVER.md) explains how to verify the existing copy or retrieve it from a machine you control.

```bash
python -m pip install -e '.[images]'
python tools/weights.py weights
python -m ai_cascade --weights weights --threads 4 photo.jpg
python -m ai_cascade --weights weights --threads 4 --full photo.jpg
```

The default research profile uses the paper’s threshold. Live inference now chooses large-image details on a grid. Use `--crop-policy corners` to reproduce the original selector. The JSON field `crop_policy` records this setting. The historical demo uses a different threshold and is available through `--profile demo`. Each output line is JSON containing the decision, executed experts, their scores, decision bounds and number of PROBE views. An early exit sets `full_score` to null because the remaining expert outputs are unknown. The final score is evidence on a normalized scale. Do not interpret it as a probability of forgery.

```python
from ai_cascade.pipeline import Detector

with Detector("weights") as detector:
    result = detector.predict("photo.jpg")
    print(result["flagged"], result["trace"])
```

The earlier `ai_cascade.detector.Detector` import is preserved for the sealed evaluation. It corresponds to `Detector("weights", crop_policy="corners")` in the current API.

Two [experimental crop policies](supplementary/probe-coverage/pairs/README.md) extend the same grid CNN to smaller images. Use `--crop-policy grid-diverse` for two native views selected jointly or `--crop-policy grid-extra` to allow a third view when the grid winner differs from both diagonal crops. The JSON field `probe_views` records the actual number of inputs. The Python API and `tools/benchmark.py` accept the same policy names.

For paired local CPU timings use `python tools/benchmark.py photos --weights weights --threads 4` with more than six supported files in the folder. The tool uses disjoint warm-up inputs per block, checks decisions and writes a new CSV in `runs/`. The published timing samples remain unchanged.

## Directory guide

- [src/ai_cascade](src/ai_cascade) contains the pixel pipeline, selector, bounded fusion, numeric model resources and CLI.
- [experiments](experiments) contains analysis, model fitting and replay code. The notebooks call these modules.
- [results](results) contains per-input predictions, timings and archived comparison tables. [Protocols and data dictionary](docs/PROTOCOL.md) explains the different panels and thresholds.
- [tests](tests) contains offline regression tests. [tools](tools) contains verification, transfer, benchmark and archive export commands.

This is research software. Some local edits and real images receive incorrect decisions. The detector provides a signal for review. A decision alone cannot establish provenance.
