"""Native PROBE detail selection on a grid covering the whole image."""

import numpy as np
import torch

from .geometry import SIDE, context_windows, diverse_windows, grid_positions
from .selector import MaskOppositeSelector, maps


def _tile(image, pos):
    x, y = pos
    return image.crop((x, y, x + SIDE, y + SIDE))


class GridSelector(MaskOppositeSelector):
    """Keep the original diagonal pair on medium frames. Only change large details."""

    @torch.inference_mode()
    def rank_grid(self, image):
        positions = grid_positions(image.size)
        net = self.model
        scores = []
        # Ranker.forward groups by four. Run the same per-window layers in
        # bounded batches here so any number of candidates can be ranked.
        for start in range(0, len(positions), 32):
            batch = positions[start : start + 32]
            features = torch.from_numpy(np.stack([maps(_tile(image, p)) for p in batch]))
            x = (torch.log1p(features) - net.mean) / net.sd
            z = net.model(x.permute(0, 3, 1, 2))
            pooled = torch.cat([z.mean((2, 3)), z.amax((2, 3))], 1)
            scores.append(net.head(pooled).flatten())
        return positions, torch.cat(scores)

    def best_grid_position(self, image):
        positions, scores = self.rank_grid(image)
        return positions[int(scores.argmax())]

    def detail(self, image):
        return _tile(image, self.best_grid_position(image))


class GridContextSelector(GridSelector):
    """Experimental grid policy. Only medium frames can use a third native view."""

    last_windows = ()
    select_windows = staticmethod(context_windows)

    def tiles(self, image, normalize):
        positions, scores = self.rank_grid(image)
        self.last_windows = self.select_windows(image.size, positions, scores.tolist())
        return torch.stack([normalize(_tile(image, pos)) for pos in self.last_windows])


class GridDiverseSelector(GridContextSelector):
    """Score the same grid at both scales. Use exactly two views when eligible."""

    select_windows = staticmethod(diverse_windows)
