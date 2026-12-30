"""Pixel coordinates shared by the live selector and the slide diagram."""

from itertools import combinations
from math import ceil, exp

SIDE = 336
CROP_POLICIES = ("grid", "grid-diverse", "grid-extra", "corners")


def axis_starts(length):
    """Anchor both ends and the midpoint. Adjacent windows leave no gaps."""
    if length < SIDE:
        raise ValueError("A PROBE crop needs at least 336 pixels on each axis")
    if length == SIDE:
        return [0]
    count = ceil(length / SIDE)
    count += int(count % 2 == 0)
    return [round(i * (length - SIDE) / (count - 1)) for i in range(count)]


def grid_positions(size):
    xs, ys = map(axis_starts, size)
    return [(x, y) for y in ys for x in xs]


def context_windows(size, positions, scores):
    """Keep the grid winner and the highest-ranked corner's diagonal without duplicates."""
    dx, dy = (side - SIDE for side in size)
    if min(dx, dy) < 0 or not 0 < max(dx, dy) < SIDE:
        raise ValueError("A native pair requires a long edge of 337–671 pixels")
    winner = positions[max(range(len(scores)), key=scores.__getitem__)]
    # Use the original corner order for stable ties, including narrow images.
    corners = ((0, 0), (dx, dy), (dx, 0), (0, dy))
    first = max(corners, key=lambda p: scores[positions.index(p)])
    opposite = (dx - first[0], dy - first[1])
    return tuple(dict.fromkeys((winner, first, opposite)))


def diverse_windows(size, positions, scores):
    """Choose two distinct native windows by CNN score and spatial diversity."""
    if min(size) < SIDE or not SIDE < max(size) < 2 * SIDE:
        raise ValueError("A native pair requires a long edge of 337–671 pixels")
    # Rounding on an axis of length 337 can produce duplicate origins.
    unique = dict.fromkeys(positions)
    logits = {p: float(scores[positions.index(p)]) for p in unique}
    ranked = sorted(unique, key=lambda p: -logits[p])
    weights = {p: 1 / (1 + exp(min(700, -logits[p]))) for p in ranked}

    def value(pair):
        a, b = pair
        w = max(0, SIDE - abs(a[0] - b[0]))
        h = max(0, SIDE - abs(a[1] - b[1]))
        # Gram determinant of normalized masks weighted by the square roots of their scores.
        similarity = w * h / SIDE**2
        return weights[a] * weights[b] * (1 - similarity**2)

    return max(combinations(ranked, 2), key=value)
