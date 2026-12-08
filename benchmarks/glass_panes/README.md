# Glass pane reconstruction benchmark

Compare DA3-LARGE with buffered and causal Depth Pro 2-L on the Apartment, Conference Room and Office B clips featured in the GlassRecon README. Each method receives the same 24 RGB images and supplied poses per scene. Six interleaved camera views are held out. The input frame IDs, held-out IDs and source pane rectangles are fixed in [scenes.json](scenes.json). Rectangles use RGB pixel coordinates with exclusive right and bottom bounds.

## Recorded results

| Shared pane MAE (cm) | DA3-LARGE | Depth Pro 2-L buffered | Depth Pro 2-L causal | Shared pixels |
|---|---:|---:|---:|---:|
| Apartment | 7.88 | 343.54 | 381.51 | 820 |
| Conference room | 14.19 | 11.32 | 17.93 | 12,475 |
| Office B | 0.58 | 4.39 | 9.27 | 2,347 |

Depth Pro 2 uses a 16-frame window. Buffered inference overlaps four frames, while causal inference attends only to available frames. All three reconstructions use the same five-frame sensor alignment and 2 cm nvblox voxels. Held-out laser points must project inside the source rectangle and agree with its laser depth within 5 cm. Shared pane MAE averages absolute camera-depth error over pixels where all three meshes have a hit. The full results also report each method's coverage and whole-view error. These scores describe one glass region in each clip.

![Held-out pane depth errors](results/comparison.png)

[Per-view and pooled metrics](results/results.json) · [Office B single-frame and buffered evaluation](results/office_single_vs_video.json) · [Office B native and aligned causal evaluation](results/office_causal.json)

## Rebuild and view

Run from the repository root with the three [prepared ScanNet++ sequences](../../docs/scannetpp.md), including laser depth arrays under each scene's `reference/depth/`. Use the DA3 and nvblox Python environments from the [project setup](../../README.md). Install the optional Depth Pro 2 adapter in the nvblox environment; evaluation and plotting also use Matplotlib.

```bash
uv pip install --python "$NVBLOX_PYTHON" -e '.[depthpro2,mapping,viewer]' matplotlib
bench=benchmarks/glass_panes
run=outputs/glass_panes_run
"$NVBLOX_PYTHON" "$bench/run.py" --data-root data/scannetpp --run-dir "$run" --da3-python "$DA3_PYTHON"
"$NVBLOX_PYTHON" "$bench/evaluate.py" --data-root data/scannetpp --run-dir "$run"
"$NVBLOX_PYTHON" "$bench/serve.py" --run-dir "$run" --host 0.0.0.0 --port 8107
```

Use a fresh run directory for reconstruction. DA3 can load a local checkpoint with `--da3-model` or reuse prediction caches via `--da3-cache-root PATH` with the layout `PATH/<scene>/predictions/`. Depth Pro 2 accepts a local checkpoint with `--depthpro-model`. Weights default to their Hugging Face model IDs. The run directory holds intermediate predictions, meshes, evaluation metrics and the per-view arrays needed by Viser. The compact files in `results/` are the recorded reference measurements.

Select a scene and held-out view in Viser. Switching models preserves the camera. Green points show laser samples. The error overlay uses red for excessive depth and blue for insufficient depth, saturating at ±20 cm.

## Office B frame latency

Use the Office B sequence prepared by the reconstruction command. Run the three modes consecutively on the same GPU. Each mode warms up on the clip, then replays it three times at capture timestamps. The timer starts with decoded RGB in memory and ends with depth available on the CPU. The buffered measurement includes the wait for future frames. These timings exclude alignment and map integration.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
sequence="$run/8a20d62ac0/sequence"
timing="$run/latency"
"$DA3_PYTHON" "$bench/latency.py" --sequence "$sequence" --mode da3 --output "$timing"
for mode in buffered unbuffered; do
  "$NVBLOX_PYTHON" "$bench/latency.py" --sequence "$sequence" --mode "$mode" --output "$timing"
done
"$NVBLOX_PYTHON" "$bench/plot_latency.py" --input "$timing"
```

Use `--model-id` to supply local weights when timing. On the RTX PRO 5000 Blackwell the median RGB-to-depth latency was 36.0 ms for DA3-LARGE, 13.7 ms for causal Depth Pro 2-L and 1.74 s for buffered Depth Pro 2-L. [Per-frame measurements](results/latency.csv) · [Latency plot](results/latency.png)
