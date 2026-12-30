#!/usr/bin/env bash
# Run from ~/Projects/deepfake-routing. Reuse an audited draw and the validated score cache when requested.
set -euo pipefail
out=results/balanced-validation
src=scripts/balanced_validation
run=scripts/swin_face_head/expert_python.sh
mkdir -p "$out"
stage=${1:-freeze}
case "$stage" in
  freeze|score|select) ;;
  *) echo "Use freeze, score or select" >&2; exit 64 ;;
esac
if [[ -f "$out/jobs.txt" ]]; then
  prev=$(tr ' ' ',' < "$out/jobs.txt")
  if [[ -n $(squeue -h -j "$prev" -o %i 2>/dev/null || true) ]]; then
    echo "The existing run is still queued or active: $prev" >&2
    exit 1
  fi
fi
deps=()
ids=()
submit(){
    local phase=$1 command=$2 job
    shift 2
    job=$(sbatch --parsable --job-name="bal-$phase" -c1 -o "$out/$phase-%j.log" "${deps[@]}" "$@" --wrap="bash $run $command")
    ids+=("$job")
    echo "${ids[*]}" > "$out/jobs.txt"
    deps=(--dependency="afterok:$job" --kill-on-invalid-dep=yes)
    echo "$phase $job"
}
if [[ "$stage" == freeze ]]; then
    submit freeze "$src/freeze.py" -p cpu --mem=5G -t 00:12:00
else
    test -s "$out/audit.json"
fi
if [[ "$stage" != select ]]; then
    if [[ "${DEVICE:-gpu}" == cpu ]]; then
        submit score "$src/score.py --cpu" -p cpu --mem=13G -t 07:45:00
    else
        submit score "--gpu $src/score.py" --gpus=1 --mem=15G -t 00:35:00
    fi
else
    test -s "$out/scored.json"
fi
submit select "$src/balanced.py" -p cpu --mem=8G -t 00:15:00
