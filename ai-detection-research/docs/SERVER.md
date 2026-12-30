# Weights and server recipes

## Optional local inference

The six notebooks use the bundled scores. Live prediction also needs the seven files in [weights.json](../src/ai_cascade/resources/weights.json), totaling 3.21 GB. The manifest includes relative paths, file sizes and SHA-256 digests. The files are already available under `~/Projects/deepfake-routing/models` on the research server.

From the package root, choose one of the following commands. Replace USER and HOST with your SSH account and server.

```bash
# Verify an existing model directory in place.
python tools/weights.py /path/to/models

# Copy only the required files from a mounted directory.
python tools/weights.py weights --from-dir /path/to/models

# Retrieve only the required files from the research server.
python tools/weights.py weights --from-ssh 'USER@HOST:/home/USER/Projects/deepfake-routing/models' --port 2222
```

A matching file is reused. A mismatched file is left untouched and verification fails. Keep weights, private photos and run outputs out of version control. Check the original model and dataset licenses before redistribution. The image dependencies tested on the server are recorded in [constraints-images.txt](../constraints-images.txt).

## Use the existing server installation

Run these commands from the original project checkout on the server. They use the existing Slurm environment and model tree. Replace the image path with a file inside the mounted project.

```bash
cd ~/Projects/deepfake-routing
PK=ai-detection-research
RUN=scripts/swin_face_head/expert_python.sh
srun -p cpu -c1 --mem=1G python3 "$PK/tools/weights.py" models
srun -p cpu -c4 --mem=10G bash "$RUN" "$PK/tools/server_run.py" predict --weights models --threads 4 path/to/photo.jpg
```

Append `--full` for the complete eligible ensemble. For a new selector fit use the training cache with edit coverage targets. The output must be a new file. The deployed selector stays unchanged.

```bash
cache=results/adaptive-image-router/ablation/probe-center/orientation/select2
srun -p cpu -c1 --mem=5G bash "$RUN" "$PK/tools/server_run.py" train-selector "$cache" scratch/new-selector.npz
```

## Rebuild the archive export

These three adapters require the original checkout, data and historical experiment outputs. They rewrite files under the package, including model parameters and saved results. Run them on a separate copy when preparing a new release. The archive exporter reads trusted historical Python pickles. Only use it with the original trusted artifacts.

```bash
PK=$(mktemp -d scratch/research-release-XXXXXXXX)
cp -R ai-detection-research/. "$PK/"
srun -p cpu -c1 --mem=4G bash "$RUN" "$PK/tools/export_archive.py"
srun -p cpu -c1 --mem=3G python3 "$PK/tools/export_screening.py"
srun -p cpu -c4 --mem=10G bash "$RUN" "$PK/tools/compare_pixels.py"
```

Compare tables and run the [README checks](../README.md) for a new release. Regenerated gzip headers, floating point results and recorded times can change file hashes. Review the differences before replacing a manifest. The original `SHA256SUMS` identifies this exact numerical snapshot.
