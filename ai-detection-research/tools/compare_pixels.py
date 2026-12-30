"""Compare live pixels against the original implementation, in its server environment."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / "src"),
    str(Path.cwd() / "scripts/adaptive_image_router/ablation"),
    str(Path.cwd()),
]
from low_memory import fixed_cascade
from router_data import load_view

from ai_cascade.detector import Detector


def sample(d):
    # Cover all three depths, two faces, small inputs and both kinds of paired views.
    w, h = d.width, d.height
    face = d.face_count
    return list(
        dict.fromkeys(
            [317, 12, 250, 484]
            + [
                int(d.loc[mask, "example_id"].iloc[0])
                for mask in [
                    face == 2,
                    (face == 0) & (np.minimum(w, h) < 336),
                    (face == 0) & d.corner.notna() & (np.maximum(w, h) < 672),
                    (face == 0) & d.corner.notna() & (np.maximum(w, h) >= 672),
                    (face > 0) & (d.family == "generation"),
                    (face == 0) & (d.family == "generation"),
                    *[
                        (d.family == "local-edit") & (d.label == 1) & (d.source == s)
                        for s in sorted(d.loc[d.family == "local-edit", "source"].unique())
                    ],
                ]
            ]
        )
    )


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    d = pd.read_csv(ROOT / "results/cascade/primary.csv.gz").set_index("example_id", drop=False)
    orig = pd.read_csv("results/adaptive-image-router/ablation/probe-center/primary.csv")

    def image(i):
        return load_view(orig.at[i, "path"], orig.at[i, "view"])

    ids = sample(d)
    cut = json.loads((ROOT / "src/ai_cascade/resources/model.json").read_text())["threshold"]
    previous = fixed_cascade("one-packed")
    previous.cut = cut
    records = {}
    for i in ids:
        out = {}
        previous.run(image(i), fixed_order=(2, 1, 0), exhaustive=True, record_evidence=out)
        records[i] = out
        print("original", i, out["full_score"], flush=True)
    previous.close()
    del previous
    import gc

    gc.collect()
    trials = []
    with Detector("models") as model:
        for i in ids:
            ref = records[i]
            full = model.predict(image(i), exhaustive=True)
            early = model.predict(image(i))
            diff = abs(ref["full_score"] - full["full_score"])
            delta = max(
                abs(ref[{"swinv2": "swin"}.get(s["expert"], s["expert"])] - s["score"])
                for s in full["trace"]
            )
            row = dict(
                example_id=i,
                family=d.at[i, "family"],
                faces=full["faces"],
                views=full["probe_views"],
                original=ref["full_score"],
                ported=full["full_score"],
                score_delta=diff,
                max_expert_delta=delta,
                route=">".join(s["expert"] for s in early["trace"]),
                flagged=early["flagged"],
                archived=bool(d.at[i, "expected_score"] > cut),
            )
            print(row, flush=True)
            assert early["flagged"] == full["flagged"] == (ref["full_score"] > cut)
            assert early["flagged"] == row["archived"]
            assert max(diff, delta) < 1e-5
            trials.append(row)
    pd.DataFrame(trials).to_csv(ROOT / "results/cascade/live-check.csv", index=False)


if __name__ == "__main__":
    main()
