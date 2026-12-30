"""Optional training from the server's frozen mask and feature cache."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ai_cascade.selector import Ranker


def loss(scores, target):
    cross = -(torch.softmax(3 * target, dim=1) * torch.log_softmax(scores, dim=1)).sum(dim=1).mean()
    return F.binary_cross_entropy_with_logits(scores, target) + 0.3 * cross


def fit(cache, output):
    torch.set_num_threads(1)
    torch.manual_seed(9165)
    with (cache / "teacher.csv").open() as f:
        rows = list(csv.DictReader(f))
    with np.load(cache / "train.npz", allow_pickle=False) as data:
        x = torch.from_numpy(data["x"])
        assert np.array_equal(data["idx"].repeat(2), [int(r["idx"]) for r in rows])
        assert np.array_equal(np.arange(len(x)) % 2, [int(r["label"]) for r in rows])
        y = torch.zeros((len(x), 4))
        y[1::2] = torch.tensor(data["coverage"], dtype=torch.float32)
    train = torch.tensor([r["train"] == "True" for r in rows])
    tr, va = torch.where(train)[0], torch.where(~train)[0]
    assert len(tr) == 1656 and len(va) == 240
    assert {r["group"] for r in rows if r["train"] == "True"}.isdisjoint(
        r["group"] for r in rows if r["train"] == "False"
    )
    model = Ranker()
    model.sd[:], model.mean[:] = torch.std_mean(torch.log1p(x[tr]), dim=(0, 1, 2, 3))
    model.sd.clamp_(min=1e-3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
    best = float("inf")
    for epoch in range(32):
        model.train()
        for b in tr[torch.randperm(len(tr))].split(64):
            optimizer.zero_grad()
            loss(model(x[b]), y[b]).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            current = loss(model(x[va]), y[va]).item()
        if current < best:
            best = current
            np.savez_compressed(output, **{k: v.numpy() for k, v in model.state_dict().items()})
        print(epoch + 1, current, best, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix != ".npz":
        parser.error("Choose a new .npz output file")
    fit(args.cache, args.output)
