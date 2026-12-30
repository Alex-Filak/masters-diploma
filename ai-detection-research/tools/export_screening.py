"""Copy test predictions and calibration scores for every native single-thread candidate."""

import csv
import gzip
import hashlib
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "scripts/native_single_thread"))
import report as src
from panels import D, read

dest = Path(__file__).resolve().parents[1] / "results"
out = dest / "screening"
base = D / "cal200"


def compressed(name, rows):
    with gzip.open(name, "wt", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    timings = []
    tests = []
    for name in ["by-group", "metrics", "calibration-scores"]:
        shutil.copyfile(base / f"{name}.csv", out / f"{name}.csv")
    for row in read(base / "metrics.csv"):
        task, model = row["task"], row["model"]
        _, test, _ = src.quality(task, model)
        for k, r in test.items():
            tests.append(
                dict(
                    task=task,
                    model=model,
                    row_id=k,
                    label=r["label"],
                    source=r["source"],
                    method=r["method"],
                    stratum=r["stratum"],
                    score=r["score"],
                    photo=hashlib.sha256(r["group"].encode()).hexdigest()[:20],
                )
            )
        for r in read(D / "timing" / f"{task}-{model}.csv"):
            timings.append(dict(task=task, model=model, **r))
        print(task, model, len(test), flush=True)
    compressed(out / "test.csv.gz", tests)
    compressed(out / "latency.csv.gz", timings)
    root = base / "briefing"
    scores = read(root / "guided-native-time.csv") + read(root / "guided-native-scores.csv")
    assert len(scores) == len({r["row_id"] for r in scores}) == 1741
    compressed(
        dest / "probe/cnn-scores.csv.gz",
        [{k: r[k] for k in ("row_id", "score", "units")} for r in scores],
    )


if __name__ == "__main__":
    main()
