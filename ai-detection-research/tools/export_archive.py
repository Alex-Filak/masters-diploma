"""Run in the original research checkout, using only trusted local model files."""

import hashlib
import json
import pickle
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

PACKAGE = Path(__file__).resolve().parents[1]
RES = PACKAGE / "src/ai_cascade/resources"
OUT = PACKAGE / "results"
ROOT = Path.cwd()
sys.path[:0] = [str(ROOT / "scripts/adaptive_image_router/ablation"), str(ROOT)]
import common_fusion_grid as g
from common import interval, read_policy
from order_stop_grid import DEST, POLICIES, prepare
from router_data import CHEAP, EXPERTS

A = g.O
Z = g.OUT / "probe-center"
V = Z / "orientation/select2"
B = Path("results/native-single-thread/cal200/briefing")
C = g.OUT / "competitor-resources"
spec, policy = read_policy()
bundle = spec["model"]
cut = json.loads((g.OUT / "base-fixed-pairs/frozen.json").read_text())["cuts"]["7"]


def save(obj, path):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def frame(df, path):
    df.to_csv(
        path,
        index=False,
        compression={"method": "gzip", "mtime": 0} if str(path).endswith(".gz") else None,
    )


def uid(value):
    return hashlib.sha256(str(value).encode()).hexdigest()[:20]


def copy(src, dst):
    shutil.copyfile(src, dst)


def export_model():
    import torch

    assert bundle["cfg"] == dict(rule="bounded-correction", down=0.25, up=1.5, conditional=True)
    spec = dict(threshold=cut, demo_threshold=policy["cut"], down=0.25, up=1.5, heads={})
    center, scale, banks = bundle["reference"]
    arrays = dict(center=center, scale=scale)
    # Only the PROBE and joint score banks enter the bounded correction.
    for j in (2, 3):
        model, values, global_q = banks[j]
        assert model.n_neighbors == 96 and model.leaf_size == 30 and model.algorithm == "kd_tree"
        if j == 2:
            arrays["neighbors"] = model._fit_X
        else:
            np.testing.assert_array_equal(arrays["neighbors"], model._fit_X)
        arrays[f"logits{j}"] = values
        arrays[f"quantiles{j}"] = global_q
    np.savez_compressed(RES / "reference.npz", **arrays)
    for mask in (5, 7):
        linear, boost = bundle["heads"][mask]
        sc, lr = linear[0], linear[1]
        trees = []
        for stage in boost._predictors:
            nodes = []
            for n in stage[0].nodes:
                assert not n["is_categorical"]
                nodes.append(
                    [
                        int(n["feature_idx"]) if not n["is_leaf"] else -1,
                        float(n["num_threshold"]),
                        int(n["left"]),
                        int(n["right"]),
                        float(n["value"]),
                    ]
                )
            trees.append(nodes)
        spec["heads"][str(mask)] = dict(
            mean=sc.mean_.tolist(),
            scale=sc.scale_.tolist(),
            coefficients=lr.coef_[0].tolist(),
            intercept=lr.intercept_.item(),
            base=boost._baseline_prediction.item(),
            trees=trees,
        )
    save(spec, RES / "model.json")
    mask = torch.load(
        "models/adaptive-image-router/select2/mask.pt", weights_only=True, map_location="cpu"
    )
    np.savez_compressed(RES / "selector.npz", **{k: v.numpy() for k, v in mask.items()})
    files = [
        "omniaid-face-yunet.onnx",
        "omniaid-swin/config.json",
        "omniaid-swin/preprocessor_config.json",
        "omniaid-swin/model.safetensors",
        "adaptive-image-router/effort-inference-fp32.pt",
        "social-local-edit/published-detectors/dinov2-registers-large-config.json",
        "social-local-edit/published-detectors/DINOv2_best_model_step_34999.pth",
    ]
    manifest = {}
    for name in files:
        p = Path("models") / name
        with p.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        manifest[name] = {"bytes": p.stat().st_size, "sha256": digest}
    save(manifest, RES / "weights.json")
    print("Numeric model and weight manifest exported", flush=True)


def public(df):
    cols = [k for k in ["family", "source", "method", "view", "label", *CHEAP, *EXPERTS] if k in df]
    out = df[cols].copy()
    out.insert(0, "photo", df.photo.map(uid))
    return out


def export_fusion():
    a, b, _, dev, _ = g.partitions()
    tr = pd.concat([a, b], ignore_index=True)
    broad = pd.read_csv(A / "generalist/primary-predictions.csv")
    cal = broad.query('role=="cal"').reset_index(drop=True)
    data = []
    for role, df in [
        ("fit", tr),
        ("validation", dev),
        ("calibration", cal),
        ("test", broad.query('role=="test"')),
    ]:
        r = public(df)
        r["split"] = role
        r["reference"] = False
        if role == "fit":
            from sklearn.model_selection import GroupKFold

            refs = g.sorted_ref(df)
            r.loc[refs, "reference"] = True
            r["ref_rank"] = -1
            r.loc[refs, "ref_rank"] = np.arange(len(refs))
            r["head_fold"] = -1
            for fold, (_, valid) in enumerate(GroupKFold(4).split(a, groups=a.photo)):
                r.loc[valid, "head_fold"] = fold
        else:
            r["ref_rank"] = -1
            r["head_fold"] = -1
        data.append(r)
    frame(pd.concat(data, ignore_index=True), OUT / "fusion/inputs.csv.gz")
    for f in [
        "one-crop-validation.csv",
        "one-crop-all.csv",
        "one-crop-selected.csv",
        "splits.json",
    ]:
        copy(g.DEST / f, OUT / "fusion" / f)
    print("Baseline splits", [(len(d), d.photo.nunique()) for d in data], flush=True)


def export_panel(name, env):
    f = pd.read_csv(Z / (name + ".csv"))
    ids = f.role.eq("test") if name == "primary" else np.ones(len(f), bool)
    raw = f[ids].copy()
    d = public(raw)
    if "source" not in d:
        d["source"] = raw.photo.str.split("/").str[0]
    d["width"] = raw.width
    d["height"] = raw.height
    guided = pd.read_csv(V / (name + "-guided.csv"), index_col=0)
    assert guided.index.equals(d.index)
    corners = pd.read_csv(V / (name + "-scores.csv"), index_col=0)
    choice = pd.read_csv(V / (name + "-choices.csv"), index_col=0)
    assert corners.index.equals(choice.index)
    assert choice.index.equals(f.index[f.face_count.eq(0) & f.second.notna()])
    for k in ["tl", "br", "tr", "bl"]:
        d[k] = corners[k]
    d["corner"] = choice.mask_opposite_first
    d["opposite"] = choice.mask_opposite_second
    d["probe_single"] = raw.probe
    d["probe"] = raw.probe
    for i in d.index[d.corner.notna()]:
        other = (
            raw.at[i, "probe"]
            if max(raw.at[i, "width"], raw.at[i, "height"]) >= 672
            else corners.at[i, d.at[i, "opposite"]]
        )
        d.at[i, "probe"] = max(other, corners.at[i, d.at[i, "corner"]])
    d["expected_score"] = guided.score
    d["example_id"] = d.index
    x = g.matrix(d)
    np.testing.assert_allclose(interval(bundle, x, 7)[0], guided.score, atol=1e-8)
    frame(d, OUT / "cascade" / f"{name}.csv.gz")
    if name == "primary":
        data = {}
        for method in POLICIES:
            if method == "bounded":
                continue
            state = prepare(method, x, env, bundle)
            for mask, (decision, confidence) in state["lut"].items():
                data[f"{method}_{mask}_decision"] = decision
                data[f"{method}_{mask}_confidence"] = confidence
        np.savez_compressed(OUT / "cascade/controller_outputs.npz", **data)
    print(name, len(d), flush=True)


def export_tables():
    for k in ["panels", "grid", "mixtures", "scores", "cases"]:
        copy(B / (k + ".csv"), OUT / "cascade" / (k + ".csv"))
    frozen = pd.read_csv(DEST / "validation-frozen.csv").query("budget==0")
    frame(frozen, OUT / "cascade/validation.csv")
    copy(B / "timing.csv", OUT / "runtime/paired36.csv")
    for k in ("swinv2", "trufor", "omniaid-clip-v2", "omniaid-dino-v2", "venus", "ours-one"):
        f = (B if k == "ours-one" else C) / (k + ".csv")
        copy(f, OUT / "runtime" / ("cascade.csv" if k == "ours-one" else f.name))
    systems = pd.read_csv(A / "generalist/primary-metrics.csv")
    frame(
        systems[
            systems.model.isin(
                ["trufor", "omniaid-clip-v2", "omniaid-dino-v2", "Venus-DefakerOne2"]
            )
        ],
        OUT / "runtime/competitors.csv",
    )
    copy(V / "training.csv", OUT / "probe/training.csv")
    copy(B / "probe-native-comparison.json", OUT / "probe/comparison.json")
    copy(B / "guided-native-time.csv", OUT / "probe/cnn-time.csv")


if __name__ == "__main__":
    with threadpool_limits(1):
        export_model()
        export_fusion()
        export_tables()
        env = pickle.load((DEST / "controllers.pkl").open("rb"))
        for panel in ["primary", "external", "new"]:
            export_panel(panel, env)
