"""Command line entry points; run `python -m glassrecon --help`."""

import argparse
import json
import math


def positive_float(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return value


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def model_options(parser, cached=True):
    models = ["depthpro2", "da3", "da2"]
    parser.add_argument(
        "--model", choices=models + (["cached"] if cached else []), default="da3"
    )
    parser.add_argument("--model-id", help="Hugging Face model ID or local model directory")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    parser.add_argument(
        "--process-res", type=positive_int, default=504, help="DA3 input resolution"
    )
    parser.add_argument("--prediction-dir", help="Folder containing cached <RGB-stem>.npy files")
    parser.add_argument(
        "--prediction-space",
        choices=["auto", "depth", "inverse_depth"],
        default="auto",
        help="Cached prediction convention; auto reads metadata.json",
    )


def build_parser():
    parser = argparse.ArgumentParser(description="Metric scale recovery and RGB-D reconstruction")
    commands = parser.add_subparsers(dest="command", required=True)
    predict = commands.add_parser("predict", help="Predict depth for an RGB folder")
    predict.add_argument("--image-folder", required=True)
    predict.add_argument("--output", required=True, help="New or empty output directory")
    predict.add_argument("--intrinsics", help="Camera JSON for calibrated Depth Pro 2 prediction")
    model_options(predict, cached=False)

    loc = commands.add_parser("localize", help="Estimate camera poses using ORB-SLAM3 RGB-D")
    loc.add_argument("--dataset", required=True, help="Directory with rgb.txt and depth.txt")
    loc.add_argument("--vocabulary", required=True, help="ORB-SLAM3 text vocabulary (ORBvoc.txt)")
    loc.add_argument("--intrinsics", help="Defaults to DATASET/intrinsics.json")
    loc.add_argument("--depth-units-per-meter", type=positive_float, required=True)
    loc.add_argument("--fps", type=positive_int, help="Nominal frame rate, inferred by default")
    loc.add_argument(
        "--output", required=True, help="New or empty directory for poses and settings"
    )

    live = commands.add_parser(
        "live", help="Replay RGB-D with supplied poses or online ORB-SLAM3 and nvblox in Viser"
    )
    live.add_argument("--dataset", required=True, help="Registered RGB-D sequence directory")
    live.add_argument("--intrinsics", help="Defaults to DATASET/intrinsics.json")
    live.add_argument("--depth-units-per-meter", type=positive_float, required=True)
    live.add_argument(
        "--trajectory-source",
        choices=("orb", "dataset"),
        help="Initial source: ORB if configured, otherwise DATASET/poses.txt",
    )
    live.add_argument("--orb-python", help="Python with the ORB-SLAM3 extra for online tracking")
    live.add_argument("--orb-vocabulary", help="ORBvoc.txt for online tracking")
    live.add_argument(
        "--fps", type=positive_int, help="Nominal ORB camera rate, inferred by default"
    )
    live.add_argument("--model-python", required=True, help="Python with DA3-LARGE installed")
    live.add_argument("--model-id", default="depth-anything/DA3-LARGE")
    live.add_argument("--output", required=True, help="New or empty directory for the online maps")
    live.add_argument("--host", default="127.0.0.1")
    live.add_argument("--port", type=positive_int, default=8091)
    live.add_argument(
        "--playback-rate", type=positive_float, default=1.0, help="1 = capture timing"
    )
    live.add_argument("--max-frames", type=positive_int, help="Replay only the first N frames")
    live.add_argument(
        "--alignment-iterations",
        type=positive_int,
        default=12,
        help="Regional alignment trials per image tile (offline pipeline: 100)",
    )
    live.add_argument(
        "--viewer-every",
        type=positive_int,
        default=3,
        help="Publish the colored cloud every N fused frames",
    )
    live.add_argument("--viewer-max-points", type=positive_int, default=120_000)
    live.add_argument(
        "--autoplay", action="store_true", help="Start without the Viser Start button"
    )
    live.add_argument("--exit-after-run", action="store_true", help="Close Viser after export")

    recon = commands.add_parser("reconstruct", help="Reconstruct a TUM-format RGB-D sequence")
    recon.add_argument("--dataset", required=True, help="Directory with rgb.txt and depth.txt")
    recon.add_argument("--output", required=True, help="New or empty output directory")
    recon.add_argument("--intrinsics", help="JSON containing width, height, fx, fy, cx, cy")
    recon.add_argument(
        "--valid-mask-dir", help="Optional <RGB-stem>.png masks, 255 for valid pixels"
    )
    recon.add_argument(
        "--depth-units-per-meter",
        type=positive_float,
        default=5000.0,
        help="Stored units per meter (ScanNet++ PNG=1000, metric NPY=1, TUM PNG=5000)",
    )
    recon.add_argument("--max-time-difference", type=positive_float, default=0.02)
    recon.add_argument(
        "--start", type=int, default=0, help="Start index after RGB/depth association"
    )
    recon.add_argument("--stride", type=positive_int, default=1)
    recon.add_argument("--max-frames", type=positive_int)
    model_options(recon)
    recon.add_argument(
        "--depth-source",
        choices=["aligned", "sensor", "metric", "predicted"],
        default=None,
        help="Use predicted for native metric model depth, aligned for sensor-fitted predictions",
    )
    recon.add_argument("--alignment", choices=["local", "global"], default="local")
    recon.add_argument(
        "--fusion-policy",
        choices=["replace", "conservative", "multiview"],
        default="replace",
        help="Per-frame replacement, conservative completion, or fixed-lag multi-view recovery",
    )
    recon.add_argument("--window-size", type=positive_int, default=5)
    recon.add_argument("--temporal-weight", type=positive_float, default=1.0)
    recon.add_argument("--rows", type=positive_int, default=4)
    recon.add_argument("--cols", type=positive_int, default=4)
    recon.add_argument("--samples", type=positive_int, default=10)
    recon.add_argument("--iterations", type=positive_int, default=100)
    recon.add_argument("--seed", type=int, default=0)
    recon.add_argument("--min-depth", type=positive_float, default=0.1)
    recon.add_argument("--max-depth", type=positive_float, default=10.0)
    recon.add_argument("--pose-source", choices=["odometry", "file"], default="odometry")
    recon.add_argument(
        "--pose-file", help="TUM timestamp tx ty tz qx qy qz qw camera-to-world poses"
    )
    recon.add_argument(
        "--pose-max-difference",
        type=float,
        default=0.05,
        help="Maximum distance to each bracketing pose in seconds (0 uses exact timestamps)",
    )
    recon.add_argument(
        "--tracking-depth",
        choices=["aligned", "sensor", "metric"],
        default="sensor",
        help="Depth used for odometry; fusion still follows --depth-source",
    )
    recon.add_argument("--odometry-depth-difference", type=positive_float, default=0.07)
    recon.add_argument(
        "--backend",
        choices=["open3d", "nvblox"],
        default="open3d",
        help="TSDF fusion backend; nvblox requires its CUDA environment",
    )
    recon.add_argument(
        "--voxel-size", type=positive_float, default=0.02, help="TSDF voxel size, meters"
    )
    recon.add_argument(
        "--sdf-trunc", type=positive_float, default=0.08, help="TSDF truncation, meters"
    )
    recon.add_argument("--on-failure", choices=["stop", "skip"], default="stop")
    recon.add_argument("--save-predictions", action="store_true")
    recon.add_argument("--save-depths", action="store_true", help="Save metric float32 NPY maps")
    recon.add_argument("--live-view", action="store_true", help="Show cumulative fusion in Viser")
    recon.add_argument("--viewer-host", default="127.0.0.1")
    recon.add_argument("--viewer-port", type=positive_int, default=8080)
    recon.add_argument(
        "--viewer-every",
        type=positive_int,
        default=10,
        help="Refresh the live map every N integrated frames",
    )
    recon.add_argument("--viewer-max-points", type=positive_int, default=200_000)
    recon.add_argument(
        "--keep-viewer",
        action="store_true",
        help="Keep Viser running after reconstruction until Ctrl+C",
    )

    view = commands.add_parser("view", help="Explore a saved reconstruction in Viser")
    view.add_argument("--result", required=True, help="Reconstruction output directory")
    view.add_argument("--host", default="127.0.0.1", help="Viewer bind address")
    view.add_argument("--port", type=positive_int, default=8080)
    view.add_argument(
        "--max-points",
        type=positive_int,
        default=500_000,
        help="Maximum displayed cloud points (does not change saved geometry)",
    )
    view.add_argument(
        "--max-cameras",
        type=positive_int,
        default=100,
        help="Maximum displayed trajectory camera frustums",
    )
    view.add_argument(
        "--point-size", type=positive_float, default=0.005, help="Initial point size in meters"
    )
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in {"view", "live"} and args.port > 65535:
        parser.error("--port must be between 1 and 65535")
    if args.command == "reconstruct":
        if args.depth_source == "metric" and args.depth_units_per_meter != 1:
            parser.error("Prepared metric depth requires --depth-units-per-meter 1")
        if args.depth_source == "metric" and args.pose_source != "file":
            parser.error("Prepared metric depth requires supplied poses")
        if not math.isfinite(args.pose_max_difference) or args.pose_max_difference < 0:
            parser.error("--pose-max-difference must be finite and nonnegative")
        if args.start < 0 or args.seed < 0:
            parser.error("--start and --seed must be nonnegative")
        if args.samples < 2 or args.min_depth >= args.max_depth:
            parser.error("Require --samples >= 2 and --min-depth < --max-depth")
        if (args.pose_source == "file") != (args.pose_file is not None):
            parser.error("Use --pose-source file and --pose-file together")
        if args.sdf_trunc <= args.voxel_size:
            parser.error("--sdf-trunc must exceed --voxel-size")
        if args.viewer_port > 65535:
            parser.error("--viewer-port must be between 1 and 65535")
        if args.keep_viewer and not args.live_view:
            parser.error("--keep-viewer requires --live-view")
    live_viewer = None
    try:
        if args.command == "live":
            from .live import serve_live
            from .viewer import LiveReconstructionViewer

            live_viewer = LiveReconstructionViewer(args.host, args.port, args.viewer_max_points)
            serve_live(args, live_viewer)
            return
        if args.command == "localize":
            from .orb_frontend import localize

            result = localize(
                args.dataset,
                args.vocabulary,
                args.depth_units_per_meter,
                args.output,
                intrinsics=args.intrinsics,
                fps=args.fps,
            )
            print(json.dumps(result, indent=2), flush=True)
            return
        if args.command == "view":
            from .viewer import serve

            serve(args)
            return
        from .pipeline import predict_folder, reconstruct

        if args.command == "predict":
            result = predict_folder(args)
        else:
            if args.live_view:
                from .viewer import LiveReconstructionViewer

                live_viewer = LiveReconstructionViewer(
                    args.viewer_host, args.viewer_port, args.viewer_max_points
                )
            result = reconstruct(args, observer=live_viewer)
        print(json.dumps(result, indent=2), flush=True)
        if live_viewer is not None and args.keep_viewer:
            print("Reconstruction complete. Viser remains available; Ctrl+C to close.", flush=True)
            live_viewer.wait()
    except KeyboardInterrupt:
        if args.command != "live":
            raise
    except (ValueError, OSError, ImportError, RuntimeError) as exc:
        parser.exit(1, f"glassrecon: {exc}\n")
    finally:
        if live_viewer is not None:
            live_viewer.stop()
