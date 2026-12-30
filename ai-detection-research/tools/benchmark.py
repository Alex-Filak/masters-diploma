"""Time the packaged CPU detector on a directory of local images in paired blocks."""

import argparse
import csv
import hashlib
import io
import statistics
import time
from pathlib import Path

import cv2
import torch

from ai_cascade.geometry import CROP_POLICIES
from ai_cascade.pipeline import Detector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--crop-policy", choices=CROP_POLICIES, default="grid")
    parser.add_argument("--block", type=int, default=6)
    parser.add_argument("--output", type=Path, default=Path("runs/paired.csv"))
    args = parser.parse_args()
    paths = sorted(
        p
        for p in args.images.iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"} and p.is_file()
    )
    if not (len(paths) > args.block > 0 and args.threads > 0):
        parser.error("Use positive threads and supply more images than the block size")
    cv2.setNumThreads(1)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    results = {False: [], True: []}
    with args.output.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["block", "index", "sha256", "full", "threads", "wall_s", "cpu_s", "calls", "flagged"]
        )
        for b, start in enumerate(range(0, len(paths), args.block)):
            subset = paths[start : start + args.block]
            warm = paths[-1] if b == 0 else paths[0]
            block = [p.read_bytes() for p in subset]
            previous = []
            for full in (True, False) if b % 2 == 0 else (False, True):
                with Detector(args.weights, crop_policy=args.crop_policy) as engine:
                    engine.predict(warm, exhaustive=full)
                    flags = []
                    for i, payload in enumerate(block):
                        buf = io.BytesIO(payload)
                        begin = time.perf_counter()
                        cpu = time.process_time()
                        result = engine.predict(buf, exhaustive=full)
                        cpu = time.process_time() - cpu
                        wall = time.perf_counter() - begin
                        results[full].append(wall)
                        flags.append(result["flagged"])
                        writer.writerow(
                            [
                                b,
                                start + i,
                                hashlib.sha256(payload).hexdigest(),
                                full,
                                args.threads,
                                wall,
                                cpu,
                                len(result["trace"]),
                                flags[-1],
                            ]
                        )
                        stream.flush()
                        print(
                            f"{start + i + 1}/{len(paths)}  full={full}  {wall:.3f} s", flush=True
                        )
                if previous and previous != flags:
                    raise RuntimeError(f"Different decisions in block {b}")
                previous = flags
    for full, times in results.items():
        print(f"full={full}  mean={statistics.mean(times):.3f} s  n={len(times)}")


if __name__ == "__main__":
    main()
