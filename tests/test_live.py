import json
import sys
import time
from concurrent.futures import Future
from contextlib import nullcontext
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from glassrecon import live
from glassrecon.cli import build_parser
from glassrecon.orb_stream import OrbPose


def test_replay_starts_fresh_run_and_preserves_original_output(tmp_path, monkeypatch):
    viewer = Mock()
    output = tmp_path / "office"
    office = tmp_path / "8a20d62ac0"
    kitchen = tmp_path / "45ba9ea301"
    for scene in (office, kitchen):
        scene.mkdir()
        (scene / "intrinsics.json").touch()
        for channel in ("rgb", "depth"):
            (scene / f"{channel}.txt").write_text(f"10 {channel}/frame.png\n")
    (kitchen / "poses.txt").write_text("10 1 2 3 0 0 0 1\n")
    vocabulary = tmp_path / "ORBvoc.txt"
    vocabulary.touch()
    args = SimpleNamespace(
        trajectory_source="orb",
        max_frames=None,
        orb_python=sys.executable,
        orb_vocabulary=str(vocabulary),
        dataset=str(office),
        intrinsics="office.json",
        depth_units_per_meter=1000,
        output=str(output),
        autoplay=False,
        exit_after_run=False,
    )
    viewer.wait_for_start.return_value = (
        "Kitchen (45ba9ea301)",
        "Raw sensor depth",
        "Dataset reference (poses.txt)",
    )
    viewer.wait_for_replay.return_value = (
        "Office B (8a20d62ac0)",
        "GlassRecon recovered depth",
        "ORB-SLAM3 (online)",
    )
    runs = []

    def replay(settings, observer, source):
        assert observer is viewer
        runs.append(
            (
                settings.output,
                settings.dataset,
                settings.intrinsics,
                source,
                settings.trajectory_source,
            )
        )
        return {"interrupted": len(runs) == 2}

    monkeypatch.setattr(live, "run_live", replay)
    live.serve_live(args, viewer)
    options = viewer.add_replay_options.call_args.args[3]
    assert "Dataset reference (poses.txt)" in options["Kitchen (45ba9ea301)"]
    assert options["Office B (8a20d62ac0)"] == ("ORB-SLAM3 (online)",)
    assert runs == [
        (str(output), kitchen, None, "sensor", "dataset"),
        (str(output / "replays/run_002"), office, "office.json", "glassrecon", "orb"),
    ]
    viewer.wait_for_replay.assert_called_once_with()
    assert args.output == str(output) and not args.autoplay


def prepare_replay(tmp_path, monkeypatch, segment_ids, before_track, predict):
    # This fixture starts with calibration, RGB and raw depth.
    dataset = tmp_path / "rgbd"
    for folder in ("rgb", "depth"):
        (dataset / folder).mkdir(parents=True)
    width, height = 32, 24
    camera = dict(width=width, height=height, fx=30, fy=30, cx=15.5, cy=11.5)
    (dataset / "intrinsics.json").write_text(json.dumps(camera))
    xx = np.indices((height, width))[1].astype(np.uint8)
    raw = 1000 + xx.astype(np.uint16) * 30
    raw[7, 5] = 0
    packets = []
    for index, segment in enumerate(segment_ids):
        key = f"frame_{index:02d}"
        stamp = 10.0 + 0.01 * index
        rgb = np.stack([xx, np.zeros_like(xx), np.full_like(xx, index)], axis=-1)
        Image.fromarray(rgb).save(dataset / "rgb" / f"{key}.png")
        Image.fromarray(raw).save(dataset / "depth" / f"{key}.png")
        pose = None
        if segment is not None:
            pose = np.eye(4)
            pose[0, 3] = 4.0 * segment
        packets.append(
            OrbPose(index, stamp, key, pose, segment, "OK" if pose is not None else "LOST")
        )
    for folder in ("rgb", "depth"):
        (dataset / f"{folder}.txt").write_text(
            "".join(f"{p.timestamp} {folder}/{p.key}.png\n" for p in packets)
        )

    def stream():
        for packet in packets:
            before_track(packet.index)
            yield packet

    monkeypatch.setattr(live, "open_orb_poses", lambda *args, **kwargs: nullcontext(stream()))
    predictor = Mock()
    predictor.predict.side_effect = predict
    monkeypatch.setattr(live, "DA3Worker", lambda *args, **kwargs: nullcontext(predictor))
    vocabulary = tmp_path / "ORBvoc.txt"
    vocabulary.touch()
    args = build_parser().parse_args(
        [
            "live",
            "--dataset",
            str(dataset),
            "--output",
            str(tmp_path / "out"),
            "--orb-python",
            "test-orb",
            "--orb-vocabulary",
            str(vocabulary),
            "--model-python",
            "test-da3",
            "--depth-units-per-meter",
            "1000",
            "--alignment-iterations",
            "1",
            "--autoplay",
        ]
    )
    return args, packets


def test_async_tracking_queue_drops_and_segment_flush(tmp_path, monkeypatch):
    # The first six tracked frames reach the mapper. While its sixth prediction is
    # blocked, segment 1 fills and overflows the queue. Release on the last lost frame.
    segments = [0] * 6 + [None] + [1] * 5 + [None]
    started = [Event() for _ in range(6)]
    release = Event()
    predicted = []

    def before_track(index):
        if 1 <= index <= 6:
            assert started[index - 1].wait(5)
        if index == len(segments) - 1:
            release.set()

    def predict(rgb, key):
        index = int(rgb[0, 0, 2])
        assert key == f"frame_{index:02d}"
        predicted.append(index)
        if index < len(started):
            started[index].set()
        if index == 5:
            assert release.wait(5), "Tracking stalled behind depth inference"
        return 1.0 + rgb[:, :, 0].astype(np.float32) * 0.05

    args, packets = prepare_replay(tmp_path, monkeypatch, segments, before_track, predict)
    integrated = []

    def create_mapper(camera, backend):
        assert backend == "nvblox"
        frames = []
        segment = len(integrated)
        integrated.append(frames)
        mapper = Mock(integrated=0)
        mapper.metadata.return_value = {"backend": backend}
        mapper.point_cloud.return_value = (np.ones((1, 3)), np.ones((1, 3)))
        mapper.export.return_value = {}

        def integrate(rgb, depth, pose):
            # Real alignment and five-frame recovery must fill the raw sensor hole.
            np.testing.assert_allclose(depth, 1.0 + rgb[:, :, 0] * 0.03, atol=1e-4)
            assert pose[0, 3] == 4.0 * segment
            frames.append(int(rgb[0, 0, 2]))
            mapper.integrated += 1

        mapper.integrate.side_effect = integrate
        return mapper

    monkeypatch.setattr(live, "create_mapper", create_mapper)
    viewer = Mock()
    summary = live.run_live(args, viewer)
    assert summary["trajectory_source"] == "orb"
    assert summary["processed"] == len(segments)
    assert summary["tracking_unavailable"] == 2
    assert summary["mapping_queue_dropped"] == 3
    assert summary["alignment_failed"] == 0
    assert summary["integrated"] == 8
    assert summary["tracked"] == 11
    assert predicted == [0, 1, 2, 3, 4, 5, 10, 11]
    assert integrated == [list(range(6)), [10, 11]]

    # The browser sees every arriving sensor frame, including frames lost by ORB.
    assert [call.args[2] for call in viewer.on_input_rgbd.call_args_list] == [
        packet.timestamp for packet in packets
    ]
    comparisons = viewer.on_fused_rgbd.call_args_list
    assert len(comparisons) == summary["integrated"]
    for call, index in zip(comparisons, [*integrated[0], *integrated[1]], strict=True):
        rgb, sensor, recovered, stamp = call.args
        assert stamp == packets[index].timestamp and int(rgb[0, 0, 2]) == index
        assert sensor[7, 5] == 0
        np.testing.assert_allclose(recovered, 1.0 + rgb[:, :, 0] * 0.03, atol=1e-4)

    first_cloud = next(i for i, call in enumerate(viewer.mock_calls) if call[0] == "update_map")
    assert sum(call[0] == "on_tracking" for call in viewer.mock_calls[:first_cloud]) >= 5
    assert [call.args[1] for call in viewer.on_tracking.call_args_list] == [
        packet.timestamp for packet in packets
    ]
    assert 0 <= summary["first_pose_seconds"] < summary["first_cloud_seconds"]
    assert [s["tracked"] for s in summary["segments"]] == [6, 5]
    assert [s["integrated"] for s in summary["segments"]] == [6, 2]
    for index, frames in enumerate(integrated):
        output = tmp_path / "out" / f"segment_{index:03d}"
        tracked = np.loadtxt(output / "trajectory.txt", ndmin=2)
        fused = np.loadtxt(output / "fused_trajectory.txt", ndmin=2)
        np.testing.assert_array_equal(
            tracked[:, 0], [p.timestamp for p in packets if p.map_id == index]
        )
        np.testing.assert_array_equal(fused[:, 0], [packets[i].timestamp for i in frames])
        np.testing.assert_array_equal(fused[:, 1], 4.0 * index)


def test_mapper_error_with_full_queue_reaches_caller(tmp_path, monkeypatch):
    started, release = Event(), Event()

    def before_track(index):
        if index == 1:
            assert started.wait(5)
        if index == 4:
            release.set()

    def predict(rgb, key):
        started.set()
        assert release.wait(5)
        raise RuntimeError("DA3 prediction failed at frame_00")

    args, _ = prepare_replay(tmp_path, monkeypatch, [0, 0, 0, 0, None], before_track, predict)
    mapper = Mock()
    mapper.metadata.return_value = {}
    monkeypatch.setattr(live, "create_mapper", lambda *args, **kwargs: mapper)
    outcome = Future()

    def replay():
        try:
            outcome.set_result(live.run_live(args, Mock()))
        except Exception as exc:
            outcome.set_exception(exc)

    # A regression that blocks the EOF sentinel on the full queue must fail this
    # test within a bounded interval, even after the mapping worker has exited.
    Thread(target=replay, daemon=True).start()
    with pytest.raises(RuntimeError, match="DA3 prediction failed at frame_00"):
        outcome.result(timeout=10)


def test_raw_sensor_fuses_masked_metric_measurements_without_da3(tmp_path, monkeypatch):
    args, packets = prepare_replay(tmp_path, monkeypatch, [0], lambda _: None, None)
    masks = tmp_path / "rgbd/masks"
    masks.mkdir()
    valid = np.full((24, 32), 255, dtype=np.uint8)
    valid[0, 0] = 0
    Image.fromarray(valid).save(masks / f"{packets[0].key}.png")
    monkeypatch.setattr(live, "DA3Worker", Mock(side_effect=AssertionError("unexpected DA3")))
    mapper = Mock(integrated=1)
    mapper.metadata.return_value = mapper.export.return_value = {}
    mapper.point_cloud.return_value = np.ones((1, 3)), np.ones((1, 3))
    monkeypatch.setattr(live, "create_mapper", lambda *a, **kw: mapper)
    summary = live.run_live(args, Mock(), "sensor")
    assert summary["fusion_depth"] == "sensor" and summary["integrated"] == 1
    _, depth, _ = mapper.integrate.call_args.args
    assert depth[0, 0] == depth[7, 5] == 0
    assert depth[4, 3] == pytest.approx(1.09)


@pytest.mark.parametrize("depth_source", ["sensor", "glassrecon"])
def test_dataset_trajectory_fuses_all_exact_camera_poses_without_orb(
    tmp_path, monkeypatch, depth_source
):
    frame_count = 8
    args, packets = prepare_replay(
        tmp_path,
        monkeypatch,
        [0] * frame_count,
        lambda _: None,
        lambda rgb, key: 1.0 + rgb[:, :, 0].astype(np.float32) * 0.05,
    )
    # Use the public command line for mapping without an ORB installation.
    args = build_parser().parse_args(
        [
            "live",
            "--dataset",
            args.dataset,
            "--output",
            args.output,
            "--trajectory-source",
            "dataset",
            "--depth-units-per-meter",
            "1000",
            "--model-python",
            "test-da3",
            "--alignment-iterations",
            "1",
            "--playback-rate",
            "1000",
        ]
    )
    monkeypatch.setattr(live, "open_orb_poses", Mock(side_effect=AssertionError("unexpected ORB")))
    if depth_source == "sensor":
        monkeypatch.setattr(live, "DA3Worker", Mock(side_effect=AssertionError("unexpected DA3")))

    available = [index for index in range(frame_count) if index != 2]
    quat = np.sqrt(0.5)
    rows = [[packets[i].timestamp, 8 + i * 0.01, -1, 3.5, 0, 0, quat, quat] for i in available]
    np.savetxt(tmp_path / "rgbd/poses.txt", rows, fmt="%.17g")
    poses = []
    mapper = Mock(integrated=0)
    mapper.metadata.return_value = mapper.export.return_value = {}
    mapper.point_cloud.return_value = (np.ones((1, 3)), np.ones((1, 3)))

    def integrate(rgb, depth, pose):
        # Make fusion slower than playback: every available pose must still be used.
        time.sleep(0.01)
        poses.append(pose.copy())
        mapper.integrated += 1

    mapper.integrate.side_effect = integrate
    monkeypatch.setattr(live, "create_mapper", lambda *a, **kw: mapper)
    viewer = Mock()
    summary = live.run_live(args, viewer, depth_source)
    assert summary["trajectory_source"] == "dataset"
    assert summary["processed"] == frame_count and summary["tracking_unavailable"] == 1
    assert summary["tracked"] == summary["integrated"] == len(available)
    assert summary["mapping_queue_dropped"] == 0
    assert [s["segment"] for s in summary["segments"]] == [0]
    tracks = viewer.on_tracking.call_args_list
    assert tracks[2].args[3] is None
    expected_rotation = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    for mapped, index, row in zip(poses, available, rows, strict=True):
        np.testing.assert_allclose(mapped[:3, :3], expected_rotation, atol=1e-12)
        np.testing.assert_allclose(mapped[:3, 3], row[1:4])
        np.testing.assert_allclose(tracks[index].args[3], mapped)
    for filename in ("trajectory.txt", "fused_trajectory.txt"):
        exported = np.loadtxt(tmp_path / "out/segment_000" / filename)
        np.testing.assert_allclose(exported, rows, atol=1e-12)
