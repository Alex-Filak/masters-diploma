# Continuing the article and presentation

Open `ai-detection-research/` in a fresh checkout of this repository. The files below are ready to read without connecting to Nostradamus.

| Material | Russian | English |
|---|---|---|
| Current presentation · 35 slides | [PDF](presentation/briefing-ru.pdf) | [PDF](presentation/briefing-en.pdf) |
| Article draft | [PDF](article/article-ru.pdf) · [DOCX](article/article-ru.docx) | [PDF](article/article-en.pdf) · [DOCX](article/article-en.docx) |

The [figures](figures/), [dataset gallery](dataset-gallery.pdf), [confirmation results](confirmation-results.pdf) and [earlier review](research-audit.md) support the drafts. The review refers to an earlier deck. [Backup](backup/) contains the older PowerPoint files and dataset preview. The current presentations are generated directly as PDFs.

## What to check before editing the paper

The article and slides reflect different stages of the study. The [notebook guide](../README.md) maps the 35 slides to the six executed notebooks.

- Slides 15–17 and the first row of slide 26 use the [expert scores alone](../supplementary/fusion-inputs/README.md). The article and notebook 02 still describe the earlier baseline with seven auxiliary inputs.
- Slides 18–19 compare [crop selection on a grid](../supplementary/probe-coverage/pairs/README.md). The five rows on slide 19 have direct CPU measurements. Slide 20 and subsequent benchmarks use the earlier four-corner selector.
- The [results](../docs/RESULTS.md) and [protocol](../docs/PROTOCOL.md) identify the test panels, thresholds and timing conditions. Keep the results attached to the variant that produced them.

## Edit the source on Nostradamus

Connect using your existing SSH account. Keep the original project checkout on the server. It contains the publication generators, underlying image files, model weights and historical measurements. The directory name `Projects` is case-sensitive.

```bash
cat ~/.codex/AGENTS.md
cd ~/Projects/deepfake-routing
paper=docs/cpu-cascade-draft
slides=scripts/native_single_thread
output=results/native-single-thread/cal200
```

### Article

Edit `$paper/source/ru.json` and `$paper/source/en.json` for the text. The same directory contains `corpora.json` for datasets, `pipeline_figure.py` for the diagram and `build_articles.py` for tables, references and layout. The generator writes both PDFs and both DOCX files into `$paper/`. Copy any edits made directly in Word back to the source before rebuilding.

```bash
srun -p cpu -c1 --mem=3G bash "$slides/pdf.sh" "$paper/source/build_articles.py"
```

### Presentation

Start with `$slides/briefing/README.md`. The current slide order, section dividers, bilingual labels and PDF bookmarks live in `$slides/briefing/build.py`. The screening tables are in `$slides/slides.py`. The PROBE diagrams and grid comparison are in `$slides/probe_slide.py`. The other diagram and example helpers are in `$slides/briefing/`.

Generate both review PDFs and inspect them in `$output/briefing/proof/`.

```bash
srun -p cpu -c1 --mem=3G bash "$slides/pdf.sh" "$slides/briefing/build.py"
```

After review, publish the PDFs and verify their checksums.

```bash
srun -p cpu -c1 --mem=1G bash "$slides/pdf.sh" "$slides/briefing/publish.py"
(cd "$output/presentation" && sha256sum --check ready.sha256)
```

### Bring the revised documents back to Git

On the new machine, run these commands from `ai-detection-research/`. Replace `USER@HOST` with your SSH destination. The presentation path below points to the published files. The copies beside the manuscripts can be older.

```bash
server=USER@HOST
project=Projects/deepfake-routing
for lang in ru en; do
    scp -P 2222 "$server:$project/results/native-single-thread/cal200/presentation/briefing-$lang.pdf" publication/presentation/
    for ext in pdf docx; do
        scp -P 2222 "$server:$project/docs/cpu-cascade-draft/article-$lang.$ext" publication/article/
    done
done
git status --short -- publication/
```

For model inference and numerical reproduction, see the [server guide](../docs/SERVER.md). A fresh Git checkout already includes the results needed to run the notebooks.
