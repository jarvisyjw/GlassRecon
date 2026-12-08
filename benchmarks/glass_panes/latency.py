import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from glassrecon.data import CameraIntrinsics, read_index
from glassrecon.predictors import DA3Predictor, DepthPro2Predictor, resize_prediction


def main():
    parser = argparse.ArgumentParser(
        description="Measure RGB-to-depth latency on a timestamped RGB sequence."
    )
    parser.add_argument("--mode", required=True, choices=["da3", "buffered", "unbuffered"])
    parser.add_argument("--sequence", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--model-id", help="Hub ID or local weights (default: selected model's L checkpoint)"
    )
    args = parser.parse_args()
    mode, seq, out = args.mode, args.sequence, args.output
    out.mkdir(parents=True, exist_ok=True)
    items = read_index(seq / "rgb.txt")
    if not items:
        parser.error("The sequence contains no RGB frames")
    rgbs = [np.array(Image.open(seq / p).convert("RGB")) for _, p in items]
    stamps = [t - items[0][0] for t, _ in items]
    fx = CameraIntrinsics.load(seq / "intrinsics.json").fx
    model = (
        DA3Predictor(args.model_id, "cuda", 504)
        if mode == "da3"
        else DepthPro2Predictor(args.model_id, "cuda", fx)
    )

    @torch.inference_mode()
    def run(pace):
        stream = (
            None if mode == "da3" else model.model.stream(mode=mode, window=16, overlap=4, f_px=fx)
        )
        events, frames = [], []
        torch.cuda.synchronize()
        start = time.perf_counter()
        for i in range(len(items) + 1):
            last = i == len(items)
            if last and stream is None:
                break
            arrival = min(i, len(items) - 1)
            if pace:
                time.sleep(max(0, start + stamps[arrival] - time.perf_counter()))
            tic = time.perf_counter()
            if mode == "da3":
                maps = [model.predict(rgbs[i], Path(items[i][1]).stem)]
            else:
                pred = (
                    stream.flush() if last else stream.step(model.transform(rgbs[i], model.device))
                )
                maps = [
                    resize_prediction(p["depth"].float().cpu().numpy(), rgbs[0].shape[:2])
                    for p in pred
                ]
            torch.cuda.synchronize()
            end = time.perf_counter()
            events.append(dict(ms=(end - tic) * 1000, outputs=len(maps), flush=last))
            for _ in maps:
                k = len(frames)
                frames.append(
                    dict(
                        key=Path(items[k][1]).stem,
                        lookahead=arrival - k,
                        latency_ms=(end - start - stamps[k]) * 1000,
                    )
                )
        assert len(frames) == len(items)
        return dict(events=events, frames=frames)

    run(False)
    runs = [run(True) for _ in range(3)]
    cost = [sum(e["ms"] for e in r["events"]) / len(items) for r in runs]
    lat = [f["latency_ms"] for r in runs for f in r["frames"]]
    summary = dict(
        compute_mean_ms=float(np.mean(cost)),
        response_p50_ms=float(np.median(lat)),
        response_p95_ms=float(np.percentile(lat, 95)),
        lookahead_max=max(f["lookahead"] for f in runs[0]["frames"]),
    )
    (out / (mode + "_latency.json")).write_text(
        json.dumps(dict(summary=summary, runs=runs), indent=2)
    )
    print(summary)


if __name__ == "__main__":
    main()
