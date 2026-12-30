"""Geometric coverage and the two-view gate for the live PROBE selector."""

import unittest
from importlib.util import find_spec

from ai_cascade.geometry import SIDE, axis_starts, context_windows, diverse_windows, grid_positions


class GridLayout(unittest.TestCase):
    def test_diverse_windows(self):
        size = (512, 512)
        grid = grid_positions(size)
        # The next-highest score is close to the winner. The opposite corner
        # has slightly less evidence but covers a much larger new area.
        scores = [2, 1, -8, -8, -8, -8, -8, -8, 0.9]
        self.assertEqual(diverse_windows(size, grid, scores), ((0, 0), (176, 176)))
        scores[4] = 4
        scores[8] = -8
        self.assertIn((88, 88), diverse_windows(size, grid, scores))

    def test_native_context(self):
        size = (512, 512)
        grid = grid_positions(size)
        scores = [0, 0, 2, 0, 3, 0, 0, 0, 1]
        pair = ((176, 0), (0, 176))
        self.assertEqual(context_windows(size, grid, scores), ((88, 88), *pair))
        scores[4] = 0
        self.assertEqual(context_windows(size, grid, scores), pair)

    def test_native_boundary_cases(self):
        for size in [(336, 337), (337, 336), (336, 512), (671, 671)]:
            grid = grid_positions(size)
            for i, best in enumerate(grid):
                scores = [int(p == best) for p in grid]
                chosen = context_windows(size, grid, scores)
                self.assertEqual(chosen[0], best)
                self.assertEqual(len(set(chosen)), len(chosen))
                self.assertIn(len(chosen), (2, 3))
                self.assertEqual(len(set(diverse_windows(size, grid, scores))), 2)
        with self.assertRaises(ValueError):
            context_windows((336, 672), [(0, 0)], [1])

    def test_slide_example(self):
        self.assertEqual(axis_starts(1024), [0, 172, 344, 516, 688])
        coords = grid_positions((1024, 1024))
        self.assertEqual(len(coords), 25)
        self.assertEqual(coords[12], (344, 344))

    def test_border_and_center_coverage(self):
        with self.assertRaises(ValueError):
            axis_starts(SIDE - 1)
        for size in range(SIDE, 4097):
            xs = axis_starts(size)
            self.assertEqual(xs[0], 0)
            self.assertEqual(xs[-1] + SIDE, size)
            self.assertIn(round((size - SIDE) / 2), xs)
            self.assertTrue(all(0 <= b - a <= SIDE for a, b in zip(xs, xs[1:])))

    def test_landscape_and_portrait(self):
        for size in [(336, 672), (720, 1080), (1920, 1080), (1080, 1920)]:
            positions = grid_positions(size)
            self.assertEqual(positions[len(positions) // 2], tuple((s - SIDE) // 2 for s in size))


@unittest.skipUnless(
    all(find_spec(m) for m in ("torch", "torchvision", "transformers", "cv2", "PIL")),
    "Requires the optional image dependencies",
)
class LiveGrid(unittest.TestCase):
    def test_dispatch(self):
        import torch
        from PIL import Image

        from ai_cascade.experts import probe_batch
        from ai_cascade.grid import GridSelector
        from ai_cascade.selector import MaskOppositeSelector

        class Spy(GridSelector):
            def best_grid_position(self, image):
                self.seen.append(image.size)
                return 0, 0

        selector = Spy()
        selector.seen = []
        old = MaskOppositeSelector()
        for size in [(336, 336), (336, 337), (671, 512), (336, 672), (1024, 1024), (335, 900)]:
            image = Image.new("RGB", size)
            for faces in (True, False):
                batch = probe_batch(image, faces, selector)
                if faces or min(size) < SIDE or max(size) < 672:
                    self.assertTrue(torch.equal(batch, probe_batch(image, faces, old)))
                else:
                    self.assertEqual(tuple(batch.shape), (2, 3, 336, 336))
        self.assertEqual(selector.seen, [(336, 672), (1024, 1024)])


if __name__ == "__main__":
    unittest.main()
