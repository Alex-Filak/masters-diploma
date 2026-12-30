"""Two native views from one frozen CNN. No detector feedback, metadata or labels."""
from itertools import combinations
from math import exp

SIDE = 336


def overlap(a, b):
    dx = max(0, SIDE - abs(a[0] - b[0]))
    dy = max(0, SIDE - abs(a[1] - b[1]))
    return dx * dy


def plans(size, xy, scores):
    """Return pairs of indices into the row-major grid. Every tie is deterministic."""
    w, h = size
    assert min(w, h) >= SIDE and SIDE < max(w, h) < 2 * SIDE
    ids = list(dict.fromkeys(xy))
    order = sorted((xy.index(v) for v in ids), key=lambda i: -scores[i])
    first = order[0]
    corners = [xy.index(t) for t in dict.fromkeys([(0,0), (w-SIDE,h-SIDE), (w-SIDE,0), (0,h-SIDE)])]
    win = max(corners, key=lambda i: scores[i])
    def opposite(i):
        x,y = xy[i]
        return xy.index((w-SIDE-x, h-SIDE-y))
    old = (win, opposite(win))
    far = min(order[1:], key=lambda j: overlap(xy[first], xy[j]))
    p = {i:1/(1+exp(-float(scores[i]))) for i in order}
    def diversity(pair):
        i,j = pair
        similarity = overlap(xy[i], xy[j]) / SIDE**2
        return p[i] * p[j] * (1-similarity**2)
    diverse = max(combinations(order, 2), key=diversity)
    # First maximize union area, then favor the pair with the larger sum of CNN estimates.
    cover = max(combinations(order, 2), key=lambda ij:
                (-overlap(xy[ij[0]],xy[ij[1]]), p[ij[0]]+p[ij[1]]))
    return dict(current=old, top2=tuple(order[:2]), spread=(first,far), diverse=diverse,
                cover=cover, extra=tuple(dict.fromkeys((first,*old))))
