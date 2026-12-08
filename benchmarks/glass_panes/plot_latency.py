import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(
        description="Export a per-frame latency table and plot for all three modes."
    )
    parser.add_argument("--input", required=True, type=Path)
    args = parser.parse_args()
    out = args.input
    fig, ax = plt.subplots(figsize=(9, 3.7), layout="constrained")
    with (out / "latency.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["model", "repeat", "frame", "future_frames", "rgb_to_depth_ms"])
        for mode, title, color in [
            ("da3", "DA3-LARGE", "#9751a5"),
            ("buffered", "Depth Pro 2-L buffered", "#ca7027"),
            ("unbuffered", "Depth Pro 2-L causal", "#157987"),
        ]:
            data = json.loads((out / (mode + "_latency.json")).read_text())
            print(mode, data["summary"])
            for j, r in enumerate(data["runs"]):
                writer.writerows(
                    [mode, j + 1, fr["key"], fr["lookahead"], fr["latency_ms"]]
                    for fr in r["frames"]
                )
            times = np.asarray([[fr["latency_ms"] for fr in r["frames"]] for r in data["runs"]])
            ax.plot(
                np.arange(1, times.shape[1] + 1),
                np.median(times, axis=0),
                ".-",
                label=title,
                color=color,
            )
    ax.set_yscale("log")
    ax.set_ylabel("RGB arrival to depth available (ms, log scale)")
    ax.set_xlabel("Office B input frame in capture order")
    ax.grid(alpha=0.2, which="both")
    ax.legend()
    fig.savefig(out / "latency.png", dpi=160)


if __name__ == "__main__":
    main()
