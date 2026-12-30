#!/usr/bin/env bash
# Submit from the root of deepfake-routing on the server with sbatch --gpus=1.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
proj=ai-detection-research/supplementary/unseen-sources
for m in cascade omniaid-dino-v2 omniaid-clip-v2 venus; do
    bash scripts/swin_face_head/expert_python.sh --gpu "$proj/evaluate.py" "$m"
done
