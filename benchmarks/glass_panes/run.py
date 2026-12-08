"""Rebuild the nine benchmark meshes from the published frame splits."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from glassrecon.data import CameraIntrinsics, load_sequence
from glassrecon.predictors import DepthPro2Predictor, resize_prediction, write_prediction_metadata

SCENES = json.loads(Path(__file__).with_name("scenes.json").read_text())


def prepare_sequence(scene, dest, selection):
    frames, _ = load_sequence(scene)
    indexed = {f.key: f for f in frames}
    fusion = [indexed[key] for key in selection["fused_frames"]]
    seq = dest / "sequence"
    seq.mkdir(parents=True)
    images = dest / "selected_rgb"
    images.mkdir()
    for name in ("rgb", "depth", "masks", "intrinsics.json", "poses.txt"):
        (seq / name).symlink_to((scene / name).resolve(strict=True))
    for f in fusion:
        (images / f.rgb_path.name).symlink_to(f.rgb_path.resolve(strict=True))
    for kind in ("rgb", "depth"):
        keys = {getattr(f, kind + "_path").name for f in fusion}
        lines = [
            line
            for line in (scene / (kind + ".txt")).read_text().splitlines()
            if line.strip() and Path(line.split()[-1]).name in keys
        ]
        if len(lines) != len(fusion):
            raise ValueError(f"Incomplete {kind} index for {scene}")
        (seq / (kind + ".txt")).write_text("\n".join(lines) + "\n")
    return seq, fusion


def predict_video(frames, camera, cache, model_id, mode):
    import torch

    adapter = DepthPro2Predictor(model_id, "cuda", camera.fx)
    write_prediction_metadata(cache, adapter, "depthpro2")

    def tensors():
        for frame in frames:
            with Image.open(frame.rgb_path) as im:
                yield adapter.transform(np.array(im.convert("RGB")), adapter.device)

    with torch.inference_mode():
        results = adapter.model.infer_video(
            tensors(), mode=mode, f_px=camera.fx, window=16, overlap=4
        )
        for frame, prediction in zip(frames, results, strict=True):
            depth = prediction["depth"].float().cpu().numpy()
            np.save(
                cache / (frame.key + ".npy"),
                resize_prediction(depth, (camera.height, camera.width)),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/scannetpp"))
    parser.add_argument("--run-dir", type=Path, required=True, help="New or empty directory")
    parser.add_argument("--depthpro-model", default="apple/DepthPro2-L")
    parser.add_argument("--da3-model", default="depth-anything/DA3-LARGE")
    parser.add_argument("--da3-python", default=sys.executable)
    parser.add_argument(
        "--da3-cache-root", type=Path, help="Use existing SCENE/predictions directories"
    )
    args = parser.parse_args()
    if args.run_dir.exists() and any(args.run_dir.iterdir()):
        parser.error("Choose a new or empty run directory")
    for sid, selection in SCENES.items():
        dest = args.run_dir / sid
        seq, frames = prepare_sequence(args.data_root / sid, dest, selection)
        camera = CameraIntrinsics.load(seq / "intrinsics.json")
        for mode in ("da3", "buffered", "unbuffered"):
            cache = dest / (mode + "_cache")
            if mode != "da3":
                predict_video(frames, camera, cache, args.depthpro_model, mode)
            elif args.da3_cache_root:
                cache = args.da3_cache_root / sid / "predictions"
                meta = json.loads((cache / "metadata.json").read_text())
                if meta.get("model_id") != args.da3_model or meta.get("representation") != "depth":
                    raise ValueError(f"Unexpected DA3 cache metadata in {cache}")
            else:
                subprocess.run(
                    [
                        args.da3_python,
                        "-m",
                        "glassrecon",
                        "predict",
                        "--model",
                        "da3",
                        "--model-id",
                        args.da3_model,
                        "--device",
                        "cuda",
                        "--image-folder",
                        str(dest / "selected_rgb"),
                        "--output",
                        str(cache),
                    ],
                    check=True,
                )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "glassrecon",
                    "reconstruct",
                    "--dataset",
                    str(seq),
                    "--intrinsics",
                    str(seq / "intrinsics.json"),
                    "--valid-mask-dir",
                    str(seq / "masks"),
                    "--pose-source",
                    "file",
                    "--pose-file",
                    str(seq / "poses.txt"),
                    "--depth-units-per-meter",
                    "1000",
                    "--model",
                    "cached",
                    "--prediction-dir",
                    str(cache),
                    "--backend",
                    "nvblox",
                    "--fusion-policy",
                    "multiview",
                    "--depth-source",
                    "aligned",
                    "--window-size",
                    "5",
                    "--output",
                    str(dest / mode),
                ],
                check=True,
            )


if __name__ == "__main__":
    main()
