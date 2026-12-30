"""Classify one or more local images. No downloads or automatic threshold fitting."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

from .geometry import CROP_POLICIES


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("images", type=Path, nargs="+")
    p.add_argument(
        "--weights", type=Path, default=Path(os.environ.get("AI_CASCADE_WEIGHTS", "weights"))
    )
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--profile", choices=["research", "demo"], default="research")
    p.add_argument(
        "--full", action="store_true", help="Call all eligible experts for an exact score"
    )
    p.add_argument(
        "--crop-policy", choices=CROP_POLICIES, default="grid",
        help="Select the standard policy, a diverse pair, an optional extra view or the archived corners",
    )
    args = p.parse_args()
    if args.threads < 1:
        p.error("Threads must be positive")
    import cv2
    import torch

    from .pipeline import Detector

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    with Detector(args.weights, args.profile, crop_policy=args.crop_policy) as model:
        for img in args.images:
            start = perf_counter()
            result = model.predict(img, exhaustive=args.full)
            print(
                json.dumps(
                    dict(image=str(img), seconds=perf_counter() - start, **result), allow_nan=False
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
