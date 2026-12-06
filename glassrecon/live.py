"""Replay recorded RGB-D with live ORB or dataset poses and incremental dense mapping."""

import json
import shutil
import time
import warnings
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from copy import copy
from dataclasses import asdict
from pathlib import Path
from queue import Empty, Full, Queue

import numpy as np
from PIL import Image

from .alignment import AlignmentConfig, AlignmentError, recover_metric_depth
from .data import CameraIntrinsics, PoseTrajectory, load_sequence, matrix_quaternion
from .live_depth import DA3Worker
from .mapping import create_mapper
from .multiview import SlidingWindowRecovery
from .orb_stream import OrbPose, open_orb_poses
from .pipeline import prepare_output

SCENE_NAMES = {
    "0a76e06478": "Bedroom",
    "fd361ab85f": "Office",
    "c0f5742640": "Apartment",
    "08bd80ce2a": "Lounge A",
    "1b379f1114": "Lounge B",
    "33f78338cd": "Apartment B",
    "7f68c514bd": "Lounge C",
    "511061232": "Winter garden",
    "791a5c253d": "Conference room",
    "45ba9ea301": "Kitchen",
    "8a20d62ac0": "Office B",
}

FUSION_DEPTHS = {"GlassRecon recovered depth": "glassrecon", "Raw sensor depth": "sensor"}


ORB_TRAJECTORY = "ORB-SLAM3 (online)"
DATASET_TRAJECTORY = "Dataset reference (poses.txt)"
TRAJECTORY_SOURCES = {ORB_TRAJECTORY: "orb", DATASET_TRAJECTORY: "dataset"}


def _reference_trajectory(dataset, frames):
    path = dataset / "poses.txt"
    trajectory = PoseTrajectory(path)
    if set(trajectory.times).isdisjoint(frame.timestamp for frame in frames):
        raise ValueError(f"{path}: no exact pose timestamp matches the selected RGB-D frames")
    return trajectory


def _reference_poses(trajectory, frames):
    for index, frame in enumerate(frames):
        pose = trajectory.at(frame.timestamp, max_difference=0)
        state = "Reference pose" if pose is not None else "Missing reference pose"
        yield OrbPose(index, frame.timestamp, frame.key, pose, 0, state)


def _scene_label(path):
    name = SCENE_NAMES.get(path.name)
    return f"{name} ({path.name})" if name else path.name


def _discover_scenes(default):
    scenes = {_scene_label(default): default}
    for path in default.parent.iterdir():
        if all((path / name).is_file() for name in ("rgb.txt", "depth.txt", "intrinsics.json")):
            scenes[_scene_label(path)] = path
    return dict(sorted(scenes.items()))


class _SubmapPlacement:
    """Place the display in the first ORB segment's metric coordinate system."""

    def __init__(self, dataset):
        self.reference = None
        path = dataset / "poses.txt"
        if path.is_file():
            try:
                self.reference = PoseTrajectory(path)
            except (OSError, ValueError) as exc:
                warnings.warn(f"Could not use {path} for display alignment: {exc}", stacklevel=2)
        self.display_from_reference = None
        self.first_segment = None
        self.transforms = {}
        self.anchor_times = {}

    def observe(self, track, viewer):
        segment = track.map_id
        if self.first_segment is None:
            self.first_segment = segment

        new = segment not in self.transforms
        if new:
            self.transforms[segment] = np.eye(4) if segment == self.first_segment else None

        # A timestamped camera pose gives a full rigid transform between two
        # metric coordinate systems. Freeze it; ORB drives all poses within the segment.
        if self.reference is not None and segment not in self.anchor_times:
            ref_pose = self.reference.at(track.timestamp, max_difference=0)
            if ref_pose is not None:
                if segment == self.first_segment:
                    self.display_from_reference = track.pose @ np.linalg.inv(ref_pose)
                    viewer.set_scene_reference(self.display_from_reference)
                    self.anchor_times[segment] = track.timestamp
                elif self.display_from_reference is not None:
                    self.transforms[segment] = (
                        self.display_from_reference @ ref_pose @ np.linalg.inv(track.pose)
                    )
                    self.anchor_times[segment] = track.timestamp
                    viewer.begin_submap(segment, self.transforms[segment])
                    return
        if new:
            viewer.begin_submap(segment, self.transforms[segment])


def _write_pose(path, timestamp, pose):
    values = [timestamp, *pose[:3, 3], *matrix_quaternion(pose[:3, :3])]
    with path.open("a") as stream:
        stream.write(" ".join(f"{v:.17g}" for v in values) + "\n")


def _segment_dir(root, segment):
    path = root / f"segment_{segment:03d}"
    path.mkdir(exist_ok=True)
    return path


def _offer_latest(queue, item):
    """Single producer. Replace the oldest unstarted mapping frame when behind."""
    try:
        queue.put_nowait(item)
        return 0
    except Full:
        try:
            queue.get_nowait()
            dropped = 1
        except Empty:
            dropped = 0  # The mapper consumed it between the two calls.
        queue.put_nowait(item)
        return dropped


def _put_for_mapper(queue, item, worker):
    """Backpressure for reference replay and EOF, including a failed mapper on a full queue."""
    while not worker.done():
        try:
            queue.put(item, timeout=0.1)
            return
        except Full:
            continue
    worker.result()


class _MapSegment:
    def __init__(self, segment, mapper, camera, output, viewer, refresh_every):
        self.segment = segment
        self.mapper = mapper
        self.camera = camera
        self.path = _segment_dir(output, segment)
        self.viewer = viewer
        self.refresh_every = refresh_every
        self.window = SlidingWindowRecovery(camera)
        self.first_cloud_at = None
        self.failed = 0
        (self.path / "config.json").write_text(
            json.dumps({"intrinsics_used": asdict(camera), "mapper": mapper.metadata()}, indent=2)
        )

    def integrate(self, node):
        self.mapper.integrate(node["rgb"], node["depth"], node["pose"])
        recovered = "sensor" in node
        self.viewer.on_fused_rgbd(
            node["rgb"],
            node["sensor"] if recovered else node["depth"],
            node["depth"] if recovered else None,
            node["timestamp"],
            segment=self.segment,
        )
        _write_pose(self.path / "fused_trajectory.txt", node["timestamp"], node["pose"])
        count = self.mapper.integrated
        if count == 1 or count % self.refresh_every == 0:
            self.publish_cloud()
        self.viewer.on_fusion(
            count,
            pending=len(self.window.pending),
            timestamp=node["timestamp"],
            stage="Mapping",
            segment=self.segment,
        )

    def publish_cloud(self):
        points, colors = self.mapper.point_cloud()
        if len(points):
            self.viewer.update_map(points, colors, segment=self.segment)
            if self.first_cloud_at is None:
                self.first_cloud_at = time.monotonic()

    def flush(self):
        for node in self.window.flush():
            self.integrate(node)

    def process(self, frame, rgb, sensor, pose, depth, masks, config, rng):
        prediction = depth.predict(rgb, frame.key) if depth is not None else None
        sensor[(sensor < config.min_depth) | (sensor > config.max_depth)] = 0
        if masks is not None:
            with Image.open(masks / f"{frame.key}.png") as image:
                valid = np.asarray(image) == 255
            if valid.shape != sensor.shape:
                raise ValueError(f"Invalid camera mask dimensions for {frame.key}")
            sensor[~valid] = 0
            rgb[~valid] = 0
            if depth is not None:
                prediction = np.where(valid, prediction, 0)
        if depth is None:
            self.integrate(
                {"rgb": rgb, "depth": sensor, "pose": pose, "timestamp": frame.timestamp}
            )
            return
        try:
            aligned, _ = recover_metric_depth(prediction, sensor, "depth", config, rng)
        except AlignmentError:
            self.failed += 1
            self.flush()
            self.window = SlidingWindowRecovery(self.camera)
            return
        node = self.window.push(frame.key, frame.timestamp, rgb, sensor, aligned, pose)
        if node is None:
            self.viewer.on_fusion(
                self.mapper.integrated,
                pending=len(self.window.pending),
                stage="Filling depth window",
                segment=self.segment,
            )
        else:
            self.integrate(node)

    def finish(self):
        self.flush()
        summary = {
            "segment": self.segment,
            "integrated": self.mapper.integrated,
            "alignment_failed": self.failed,
        }
        if self.mapper.integrated:
            self.publish_cloud()
            summary.update(self.mapper.export(self.path))
        (self.path / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary


def _map_frames(inbox, output, camera, depth, masks, args, viewer, ready):
    segment = None
    summaries = []
    first_cloud = None
    try:
        config = AlignmentConfig(iterations=args.alignment_iterations)
        rng = np.random.default_rng(0)
        first_mapper = create_mapper(camera, backend="nvblox")
    except BaseException as exc:
        ready.set_exception(exc)
        raise
    ready.set_result(None)
    while True:
        item = inbox.get()
        if segment is not None and (item is None or item[1].map_id != segment.segment):
            summaries.append(segment.finish())
            if first_cloud is None:
                first_cloud = segment.first_cloud_at
            segment = None
        if item is None:
            return summaries, first_cloud
        frame, track, rgb, sensor = item
        if segment is None:
            mapper = (
                first_mapper
                if first_mapper is not None
                else create_mapper(camera, backend="nvblox")
            )
            first_mapper = None
            segment = _MapSegment(track.map_id, mapper, camera, output, viewer, args.viewer_every)
            del mapper
        segment.process(frame, rgb, sensor, track.pose, depth, masks, config, rng)


def run_live(args, viewer, depth_source="glassrecon"):
    dataset = Path(args.dataset)
    calibration = Path(args.intrinsics or dataset / "intrinsics.json")
    camera = CameraIntrinsics.load(calibration)
    frames, _ = load_sequence(dataset)
    frames = frames[: args.max_frames]
    source = args.trajectory_source or (
        "orb" if args.orb_python and args.orb_vocabulary else "dataset"
    )
    use_dataset = source == "dataset"
    if use_dataset:
        reference = _reference_trajectory(dataset, frames)
        pose_stream = nullcontext(_reference_poses(reference, frames))
        placement = None
    else:
        if source != "orb":
            raise ValueError(f"Unsupported trajectory source: {source}")
        if not args.orb_python or not args.orb_vocabulary:
            raise ValueError("ORB-SLAM3 needs --orb-python and --orb-vocabulary")
        if not Path(args.orb_vocabulary).is_file():
            raise FileNotFoundError(f"Missing ORB-SLAM3 vocabulary: {args.orb_vocabulary}")
        pose_stream = open_orb_poses(
            dataset,
            calibration,
            args.depth_units_per_meter,
            args.orb_python,
            args.orb_vocabulary,
            fps=args.fps,
        )
        placement = _SubmapPlacement(dataset)
    output = prepare_output(args.output)
    masks = dataset / "masks" if (dataset / "masks").is_dir() else None
    recovered = depth_source == "glassrecon"
    label = "GlassRecon" if recovered else "Raw sensor"
    viewer.configure(
        camera,
        len(frames),
        DATASET_TRAJECTORY if use_dataset else ORB_TRAJECTORY,
        f"{label} + nvblox",
        scene=dataset.name,
        scene_label=_scene_label(dataset),
        reference_trajectory=use_dataset,
    )
    if use_dataset:
        viewer.begin_submap(0, np.eye(4))
    stage = "Loading DA3 and nvblox" if recovered else "Loading nvblox"
    if not use_dataset:
        stage = "Loading ORB-SLAM3, DA3 and nvblox" if recovered else "Loading ORB-SLAM3 and nvblox"
    viewer.on_fusion(0, stage=stage)
    tracked = dropped = processed = 0
    segment_counts = {}
    first_pose = None
    interrupted = False
    last_segment = 0
    # The bounded queue carries decoded sensor frames and their current poses to the GPU mapper.
    inbox = Queue(maxsize=2)
    depth_worker = (
        DA3Worker(args.model_python, model_id=args.model_id) if recovered else nullcontext()
    )
    # Show the incoming RGB-D pair even while the tracking and depth workers warm up.
    first_rgbd = frames[0].load(args.depth_units_per_meter, camera)
    viewer.on_input_rgbd(*first_rgbd, frames[0].timestamp, segment=0)
    with (
        pose_stream as poses,
        depth_worker as depth,
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="nvblox") as pool,
    ):
        ready = Future()
        worker = pool.submit(_map_frames, inbox, output, camera, depth, masks, args, viewer, ready)
        try:
            ready.result()
        except BaseException:
            inbox.put_nowait(None)
            raise
        start = time.monotonic()
        try:
            for index, frame in enumerate(frames):
                deadline = start + (frame.timestamp - frames[0].timestamp) / args.playback_rate
                delay = deadline - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                if worker.done():
                    worker.result()
                track = next(poses, None)
                if (
                    track is None
                    or track.index != index
                    or track.key != frame.key
                    or track.timestamp != frame.timestamp
                ):
                    raise RuntimeError(f"Pose stream does not match source frame {frame.key}")
                if track.pose is not None:
                    last_segment = track.map_id
                    if placement is not None:
                        placement.observe(track, viewer)
                processed += 1
                viewer.on_tracking(
                    processed, frame.timestamp, track.state, track.pose, segment=last_segment
                )
                if index == 0:
                    rgb, sensor = first_rgbd
                    del first_rgbd
                else:
                    rgb, sensor = frame.load(args.depth_units_per_meter, camera)
                    viewer.on_input_rgbd(rgb, sensor, frame.timestamp, segment=last_segment)
                if track.pose is None:
                    continue
                if first_pose is None:
                    first_pose = time.monotonic() - start
                tracked += 1
                segment_counts[last_segment] = segment_counts.get(last_segment, 0) + 1
                _write_pose(
                    _segment_dir(output, last_segment) / "trajectory.txt",
                    frame.timestamp,
                    track.pose,
                )
                if use_dataset:
                    _put_for_mapper(inbox, (frame, track, rgb, sensor), worker)
                else:
                    dropped += _offer_latest(inbox, (frame, track, rgb, sensor))
        except KeyboardInterrupt:
            interrupted = True
        finally:
            tracking_seconds = time.monotonic() - start
            _put_for_mapper(inbox, None, worker)
        segments, cloud_at = worker.result()
        elapsed = time.monotonic() - start
    fused = sum(s["integrated"] for s in segments)
    mapped = {s["segment"]: s for s in segments}
    for segment, count in segment_counts.items():
        info = mapped.setdefault(
            segment, {"segment": segment, "integrated": 0, "alignment_failed": 0}
        )
        info["tracked"] = count
        transform = np.eye(4) if placement is None else placement.transforms[segment]
        info["display_from_segment"] = None if transform is None else transform.tolist()
        info["display_reference_timestamp"] = (
            placement.anchor_times.get(segment) if placement else None
        )
    summary = {
        "scene": dataset.name,
        "fusion_depth": depth_source,
        "trajectory_source": source,
        "selected": len(frames),
        "processed": processed,
        "tracked": tracked,
        "integrated": fused,
        "tracking_unavailable": processed - tracked,
        "mapping_queue_dropped": dropped,
        "alignment_failed": sum(s["alignment_failed"] for s in segments),
        "tracking_hz": processed / tracking_seconds,
        "fusion_hz": fused / elapsed,
        "first_pose_seconds": first_pose,
        "first_cloud_seconds": cloud_at - start if cloud_at else None,
        "elapsed_seconds": elapsed,
        "playback_rate": args.playback_rate,
        "alignment_iterations": args.alignment_iterations,
        "interrupted": interrupted,
        "segments": [mapped[key] for key in sorted(mapped)],
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if not fused and not interrupted:
        raise RuntimeError(f"No frames could be fused. See {output / 'summary.json'}")
    viewer.on_fusion(
        mapped.get(last_segment, {}).get("integrated", 0),
        stage="Replay complete",
        segment=last_segment,
    )
    return summary


def serve_live(args, viewer):
    """Keep the finished map visible and let the browser start another live run."""
    default = Path(args.dataset).resolve()
    scenes = _discover_scenes(default)
    scene = _scene_label(default)
    depth = next(iter(FUSION_DEPTHS))
    orb_available = bool(
        args.orb_python
        and shutil.which(str(args.orb_python))
        and args.orb_vocabulary
        and Path(args.orb_vocabulary).is_file()
    )
    requested = args.trajectory_source
    options = {}
    for name, path in scenes.items():
        sources = [ORB_TRAJECTORY] if orb_available else []
        if (path / "poses.txt").is_file():
            try:
                frames, _ = load_sequence(path)
                _reference_trajectory(path, frames[: args.max_frames])
            except (ValueError, OSError) as exc:
                if name == scene and requested == "dataset":
                    raise
                warnings.warn(f"Dataset trajectory unavailable for {path}: {exc}", stacklevel=2)
            else:
                sources.append(DATASET_TRAJECTORY)
        if sources:
            options[name] = tuple(sources)
    if scene not in options:
        raise ValueError(
            f"No trajectory available for {default}. Supply poses.txt or configure ORB-SLAM3."
        )
    trajectory = options[scene][0]
    if requested is not None:
        matching = [label for label in options[scene] if TRAJECTORY_SOURCES[label] == requested]
        if not matching:
            raise ValueError(
                f"Trajectory source '{requested}' unavailable for {default}. "
                "Check poses.txt or --orb-python and --orb-vocabulary."
            )
        trajectory = matching[0]
    viewer.add_replay_options(tuple(options), scene, tuple(FUSION_DEPTHS), options, trajectory)
    prepare_output(args.output)
    if not args.autoplay:
        scene, depth, trajectory = viewer.wait_for_start()
    run = 1
    while True:
        current = copy(args)
        current.dataset = scenes[scene]
        current.trajectory_source = TRAJECTORY_SOURCES[trajectory]
        if current.dataset != default:
            current.intrinsics = None
            metadata = current.dataset / "preparation.json"
            if metadata.is_file():
                current.depth_units_per_meter = json.loads(metadata.read_text()).get(
                    "depth_units_per_meter", args.depth_units_per_meter
                )
        if run > 1:
            current.output = str(Path(args.output) / "replays" / f"run_{run:03d}")
        summary = run_live(current, viewer, FUSION_DEPTHS[depth])
        print(json.dumps(summary, indent=2), flush=True)
        if args.exit_after_run or summary["interrupted"]:
            return
        scene, depth, trajectory = viewer.wait_for_replay()
        run += 1
