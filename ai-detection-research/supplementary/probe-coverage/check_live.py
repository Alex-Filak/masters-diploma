"""Compare live CPU crops with the archived experiment using server images."""
from collections import Counter

import panels as ps
from selectors_full import HERE, Image, normalize, tile, torch

from ai_cascade.experts import probe_batch
from ai_cascade.grid import GridSelector
from ai_cascade.geometry import axis_starts
from ai_cascade.selector import MaskOppositeSelector
from scripts.adaptive_image_router.router_data import load_view


def main():
    torch.set_num_threads(1)
    selector = GridSelector()
    original = MaskOppositeSelector()
    assert axis_starts(1024) == [0, 172, 344, 516, 688]
    for length in (336, 337, 500, 671, 672, 673, 1024, 1080, 1920, 4096):
        xs = axis_starts(length)
        assert xs[0] == 0 and xs[-1] == length - 336
        assert round((length - 336) / 2) in xs
        assert all(0 <= b-a <= 336 for a, b in zip(xs, xs[1:]))
    for size in [(336, 336), (336, 337), (512, 512), (671, 512), (320, 1080), (1024, 1024)]:
        image = Image.new("RGB", size)
        for faces in (True, False):
            if not faces and min(size) >= 336 and max(size) >= 672:
                continue
            assert torch.equal(probe_batch(image, faces, selector), probe_batch(image, faces, original))
    data = ps.eligible().merge(ps.read(HERE / "choices.csv.gz"), on=["panel", "example_id"],
                               validate="one_to_one", how="left")
    counts = Counter()
    for i, row in enumerate(data.itertuples()):
        image = load_view(row.path, row.view)
        expected = row.grid_x, row.grid_y
        assert selector.best_grid_position(image) == expected, (row.panel, row.example_id)
        if i % 200 == 0 or (row.panel == "primary" and row.example_id in (4231, 4269)):
            whole = image.resize((336, 336), Image.Resampling.BICUBIC)
            batch = torch.stack([normalize(whole), normalize(tile(image, expected))])
            assert torch.equal(probe_batch(image, False, selector), batch)
            print(i, row.panel, row.example_id, expected, flush=True)
        counts[row.panel] += 1
    assert counts == {key: n for key, (_, n) in ps.N.items()}
    print("All CPU crop coordinates match", dict(counts))


if __name__ == "__main__":
    main()
