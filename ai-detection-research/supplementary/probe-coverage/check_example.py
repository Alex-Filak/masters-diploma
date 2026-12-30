"""Check both large-image policies end to end on the slide 16 example, on CPU."""
from pathlib import Path
import sys

import panels as ps

sys.path[:0] = [str(ps.PK / "src"), str(Path.cwd())]
import cv2
import torch

from ai_cascade.experts import probe_batch
from ai_cascade.pipeline import Detector
from scripts.adaptive_image_router.router_data import load_view


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    index = 4231
    row = ps.paths("primary").set_index("example_id").loc[index]
    image = load_view(row.path, row.view)
    saved = ps.read(ps.HERE / "details.csv.gz").set_index(["panel", "example_id"]).loc["primary", index]
    for key, kwargs in [("grid", {}), ("corner", {"crop_policy": "corners"})]:
        with Detector("models", **kwargs) as detector:
            result = detector.predict(image)
            assert result["faces"] == 0 and result["probe_views"] == 2
            assert result["trace"][0]["expert"] == "probe"
            detector.bank.load("probe")
            views = probe_batch(image, False, detector.bank.selector)
            scores = detector.bank.model(views).flatten().tolist()
            print(key, scores, result, flush=True)
            assert abs(scores[0] - saved["whole"]) < 1e-4
            assert abs(scores[1] - saved[key]) < 1e-4
            assert abs(max(scores) - result["trace"][0]["score"]) < 1e-5
            assert result["flagged"] == (key == "grid")
            assert result["early"] == (key == "grid")


if __name__ == "__main__":
    main()
