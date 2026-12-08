import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import open3d as o3d
from PIL import Image

matplotlib.use("Agg")
from matplotlib import colors
from matplotlib import pyplot as plt

from glassrecon.data import CameraIntrinsics, PoseTrajectory, read_index
from glassrecon.evaluation import DepthMetrics, MeshSurface

MODES = ("da3", "buffered", "unbuffered")


def evaluate_scene(root, data_root, sid, selection, axes):
    modes = MODES
    name = selection["name"]
    sel = {k: v for k, v in selection.items() if k != "name"}
    dest = root / sid
    scene = data_root / sid
    cam = CameraIntrinsics.load(scene / "intrinsics.json")
    poses = PoseTrajectory(scene / "poses.txt")
    times = {Path(p).stem: t for t, p in read_index(scene / "rgb.txt")}
    paths = [dest / m for m in modes]
    expected_frames = sel["fused_frames"]
    if set(expected_frames).intersection(sel["heldout_frames"]):
        raise ValueError(f"{sid}: fusion and evaluation frames overlap")
    for path in paths:
        with (path / "frames.jsonl").open() as log:
            records = (json.loads(line) for line in log)
            integrated = [r["emitted_frame"] for r in records if r.get("status") == "integrated"]
        if integrated != expected_frames:
            raise ValueError(f"{path}: integrated frames differ from the benchmark split")
    surfaces = [MeshSurface(o3d.io.read_triangle_mesh(str(p / "mesh.ply"))) for p in paths]

    def refs(k):
        z = np.load(scene / "reference/depth" / f"{k}.npy") / 1000
        return z, (np.array(Image.open(scene / "masks" / f"{k}.png")) == 255) & (z >= 0.1) & (
            z <= 10
        )

    # Test visibility against the laser depth in the annotated source frame.
    src = sel["source_frame"]
    src_z, src_valid = refs(src)
    inv = np.linalg.inv(poses.at(times[src]))
    x0, y0, x1, y1 = sel["source_roi"]
    yy, xx = np.indices(src_z.shape)
    rays = np.stack([(xx - cam.cx) / cam.fx, (yy - cam.cy) / cam.fy, np.ones_like(xx)], axis=-1)
    whole = [DepthMetrics() for m in modes]
    pane_metrics = [DepthMetrics() for m in modes]
    common = [DepthMetrics() for m in modes]
    views = {}
    for key in sel["heldout_frames"]:
        ref, valid = refs(key)
        pose = poses.at(times[key])
        rel = inv @ pose
        xyz = rays * np.where(valid, ref, 0)[..., None] @ rel[:3, :3].T + rel[:3, 3]
        z = xyz[:, :, 2]
        u = np.rint(cam.fx * xyz[:, :, 0] / np.maximum(z, 1e-6) + cam.cx).astype(int)
        v = np.rint(cam.fy * xyz[:, :, 1] / np.maximum(z, 1e-6) + cam.cy).astype(int)
        pane = valid & (z > 0) & (u >= x0) & (u < x1) & (v >= y0) & (v < y1)
        u = u.clip(0, cam.width - 1)
        v = v.clip(0, cam.height - 1)
        pane &= src_valid[v, u] & (np.abs(z - src_z[v, u]) <= 0.05)
        depths = [s.render(cam, pose) for s in surfaces]
        shared_pixels = pane & np.logical_and.reduce([d > 0 for d in depths])
        for i, d in enumerate(depths):
            whole[i].add(d, ref, valid)
            pane_metrics[i].add(d, ref, pane)
            common[i].add(d, ref, shared_pixels)
        if not shared_pixels.any():
            continue
        yp, xp = np.where(pane)
        crop = np.s_[
            max(0, yp.min() - 15) : min(cam.height, yp.max() + 16),
            max(0, xp.min() - 15) : min(cam.width, xp.max() + 16),
        ]
        rgb = np.array(Image.open(scene / "rgb" / f"{key}.png").convert("RGB"))[crop]

        def world(z, mask):
            return ((z[mask, None] * rays[mask]) @ pose[:3, :3].T + pose[:3, 3]).astype("f")

        info = dict(pose=pose, laser=world(ref, pane), rgb=rgb)
        view = dict(n=int(pane.sum()), shared=int(shared_pixels.sum()), mae={})
        for m, d in zip(modes, depths):
            err = 100 * (d[shared_pixels] - ref[shared_pixels])
            col = (plt.get_cmap("coolwarm")(0.5 + np.clip(err, -20, 20) / 40)[:, :3] * 255).astype(
                "uint8"
            )
            panel = (rgb * 0.65).astype("uint8")
            panel[shared_pixels[crop]] = col
            info.update(
                {m + "_points": world(d, shared_pixels), m + "_colors": col, m + "_panel": panel}
            )
            view["mae"][m] = float(np.abs(err).mean())
        views[key] = view
        np.savez_compressed(dest / (key + ".npz"), **info)
    if not views:
        raise ValueError(f"{sid}: no held-out view has shared valid pane pixels")
    best = max(views, key=lambda k: views[k]["shared"])
    with np.load(dest / (best + ".npz")) as b:
        for ax, p in zip(axes, ["rgb"] + [m + "_panel" for m in modes]):
            ax.imshow(b[p])
            ax.set_xticks([])
            ax.set_yticks([])
        axes[0].set_ylabel(name + "\n" + best[-6:])
    return dict(
        name=name,
        selection=sel,
        meshes={m: str((p / "mesh.ply").relative_to(root)) for m, p in zip(modes, paths)},
        views=views,
        start=best,
        metrics={
            m: {"mesh": w.summary(), "pane": p.summary(), "common_pane": c.summary()}
            for m, w, p, c in zip(modes, whole, pane_metrics, common)
        },
    )


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate held-out mesh depth and write Viser overlays."
    )
    parser.add_argument("--data-root", type=Path, default=Path("data/scannetpp"))
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.run_dir
    scenes = json.loads(Path(__file__).with_name("scenes.json").read_text())
    fig, axes = plt.subplots(len(scenes), 4, figsize=(14, 8), layout="constrained")
    stats = {
        sid: evaluate_scene(root, args.data_root, sid, selection, row)
        for (sid, selection), row in zip(scenes.items(), axes, strict=True)
    }
    for ax, title in zip(
        axes[0], ["RGB crop", "DA3-LARGE", "Depth Pro 2-L buffered", "Depth Pro 2-L causal"]
    ):
        ax.set_title(title)
    fig.colorbar(
        plt.cm.ScalarMappable(colors.Normalize(-20, 20), cmap="coolwarm"),
        ax=axes[:, 1:].ravel().tolist(),
        orientation="horizontal",
        shrink=0.6,
        extend="both",
        label="Reconstructed minus laser depth (cm) | shared pane pixels",
    )
    fig.savefig(root / "comparison.png", dpi=155)
    (root / "results.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
