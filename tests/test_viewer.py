import json
import socket
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from glassrecon.cli import build_parser
from glassrecon.data import CameraIntrinsics
from glassrecon.viewer import LiveReconstructionViewer, camera_pose, load_reconstruction


def test_camera_pose_reorders_quaternion_without_inverting_world_transform():
    row = np.array([12.0, 1.0, 2.0, 3.0, 0.0, 0.6, 0.0, 0.8])
    rotation, position = camera_pose(row)
    np.testing.assert_array_equal(rotation, [0.8, 0.0, 0.6, 0.0])
    np.testing.assert_array_equal(position, [1.0, 2.0, 3.0])


def test_load_reconstruction_preserves_color_scale_and_camera_calibration(tmp_path):
    trimesh = pytest.importorskip("trimesh")
    mesh = trimesh.creation.box(extents=[2, 4, 6])
    mesh.visual.vertex_colors = np.tile([10, 20, 30, 255], (len(mesh.vertices), 1))
    mesh.export(tmp_path / "mesh.ply")
    points = np.arange(90, dtype=np.float32).reshape(30, 3) / 10
    colors = np.tile([12, 34, 56, 255], (30, 1))
    trimesh.points.PointCloud(points, colors=colors).export(tmp_path / "pointcloud.ply")
    (tmp_path / "trajectory.txt").write_text("0 1 2 3 0 0 0 1\n")
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "intrinsics_used": {
                    "width": 640,
                    "height": 480,
                    "fx": 500,
                    "fy": 500,
                    "cx": 320,
                    "cy": 240,
                }
            }
        )
    )
    data = load_reconstruction(tmp_path, max_points=7)
    assert data.total_points == 30 and len(data.points) == 7
    np.testing.assert_array_equal(data.colors, np.tile([12, 34, 56], (7, 1)))
    np.testing.assert_allclose(data.mesh.extents, [2, 4, 6])
    np.testing.assert_array_equal(data.mesh.visual.vertex_colors[0], [10, 20, 30, 255])
    assert data.camera_fov == pytest.approx(2 * np.arctan(480 / 1000))
    assert data.camera_aspect == pytest.approx(4 / 3)
    assert data.poses.shape == (1, 8)


def test_cloud_only_result_and_missing_geometry(tmp_path):
    trimesh = pytest.importorskip("trimesh")
    with pytest.raises(ValueError, match="No nonempty"):
        load_reconstruction(tmp_path)
    trimesh.points.PointCloud([[0, 0, 1], [1, 1, 2]]).export(tmp_path / "pointcloud.ply")
    data = load_reconstruction(tmp_path)
    assert data.mesh is None and len(data.points) == 2
    assert data.poses.shape == (0, 8)
    np.testing.assert_allclose(data.center, [0.5, 0.5, 1.5])


def test_view_command_is_independent_of_model_and_mapping_options():
    args = build_parser().parse_args(["view", "--result", "example"])
    assert args.command == "view" and args.host == "127.0.0.1"
    assert args.port == 8080 and args.max_points == 500_000
    assert not hasattr(args, "model")


@pytest.fixture
def viewer():
    pytest.importorskip("viser")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    viewer = LiveReconstructionViewer(port=port, max_points=5)
    try:
        yield viewer
    finally:
        viewer.stop()


def test_live_viewer_updates_growing_geometry_and_trajectory(viewer):
    viewer.configure(CameraIntrinsics(96, 72, 85, 85, 47.5, 35.5), 3, "odometry", "aligned")
    for index in range(3):
        pose = np.eye(4)
        pose[0, 3] = index * 0.1
        viewer.on_frame(
            {
                "processed": index + 1,
                "selected": 3,
                "integrated": index + 1,
                "skipped": 0,
                "timestamp": float(index),
                "frame_status": "integrated",
            },
            pose,
        )
        points = np.arange((index + 3) * 3, dtype=np.float32).reshape(-1, 3)
        viewer.update_map(points, np.full(points.shape, 100, dtype=np.uint8))
    assert len(viewer.positions) == 3
    # Viser treats uniform colors as sRGB and expanded per-vertex colors as linear.
    np.testing.assert_array_equal(viewer.path.colors, [87, 155, 208])
    np.testing.assert_array_equal(viewer.camera.color, [25, 74, 116])
    assert viewer.path.points.shape == (2, 2, 3)
    assert viewer.cloud.points.shape == viewer.cloud.colors.shape == (5, 3)
    np.testing.assert_allclose(viewer.camera.position, [0.2, 0, 0])
    assert "**3 / 3**" in viewer.status.content


@pytest.mark.parametrize("autoplay", [False, True])
def test_replay_button_keeps_map_until_clicked_and_starts_fresh_rounds(
    viewer, monkeypatch, autoplay
):
    sources = {"Office": ("dataset", "ORB"), "Custom": ("ORB",)}
    viewer.add_replay_options(tuple(sources), "Office", ("GlassRecon", "Raw"), sources, "dataset")
    scene, depth, trajectory = viewer._replay_options
    assert all(option.disabled for option in viewer._replay_options)
    armed = threading.Event()
    wait = viewer._start.wait

    def signal_ready():
        armed.set()
        return wait()

    monkeypatch.setattr(viewer._start, "wait", signal_ready)
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            if not autoplay:
                first = pool.submit(viewer.wait_for_start)
                assert armed.wait(3)
                assert viewer._start_button.label == "Start replay" and not first.done()
                viewer._start_button.value = True
                assert first.result(timeout=3) == ("Office", "GlassRecon", "dataset")
                assert viewer._start_button.disabled
            for next_scene in ("Custom", "Office"):
                viewer.on_tracking(1, 1.0, "OK", np.eye(4))
                viewer.on_tracking(2, 2.0, "LOST", None)
                viewer.update_map(np.zeros((1, 3)), np.zeros((1, 3), dtype=np.uint8), segment=0)
                viewer.on_fusion(1, timestamp=1.0, stage="Replay complete", segment=0)
                assert len(viewer.positions) == 1
                cloud, status, button = viewer.cloud, viewer.status.content, viewer._start_button
                armed.clear()
                replay = pool.submit(viewer.wait_for_replay)
                assert armed.wait(3)
                assert viewer._start_button.label == "Replay" and not viewer._start_button.disabled
                assert button is None or button is viewer._start_button
                assert (
                    not replay.done() and viewer.cloud is cloud and viewer.status.content == status
                )
                scene.value = next_scene
                assert trajectory.options == sources[next_scene]
                assert trajectory.value == "ORB"
                if next_scene == "Office":
                    trajectory.value = "dataset"
                depth.value = "Raw"
                viewer._start_button.value = True
                assert replay.result(timeout=3) == (next_scene, "Raw", trajectory.value)
                assert all(option.disabled for option in viewer._replay_options)
                assert viewer._start_button.disabled and viewer._processed == viewer._missing == 0
                assert viewer._tracking_time is None and viewer._fusion_time is None
                assert viewer.cloud is None and viewer.camera is None and viewer.positions == []
        finally:
            viewer._start.set()  # Release a blocked worker even when an assertion fails.


def test_stream_keeps_tracking_and_fusion_separate_across_gaps_and_resets(viewer, monkeypatch):
    clock = SimpleNamespace(now=0)
    monkeypatch.setattr("glassrecon.viewer.time", SimpleNamespace(monotonic=lambda: clock.now))
    viewer.configure(CameraIntrinsics(96, 72, 85, 85, 47.5, 35.5), 6, "ORB-SLAM3", "GlassRecon")
    points = np.arange(18, dtype=np.float32).reshape(-1, 3)
    colors = np.full(points.shape, 100, dtype=np.uint8)
    pose = np.eye(4)
    viewer.on_tracking(1, 1.0, "OK", pose)
    pose[0, 3] = 0.2
    clock.now = 1
    viewer.on_tracking(2, 2.0, "OK", pose)
    viewer.update_map(points, colors, segment=0)
    viewer.on_fusion(1, pending=1, timestamp=1.0, segment=0)
    assert "Latest input: 2.000000 s" in viewer.status.content
    assert "Latest fused frame: 1.000000 s" in viewer.status.content
    viewer.on_tracking(3, 3.0, "LOST", None)
    assert "LOST" in viewer.status.content and not viewer.camera.visible
    clock.now = 4
    pose[0, 3] = 8.0
    viewer.on_tracking(4, 4.0, "OK", pose)
    assert viewer.camera.visible
    np.testing.assert_allclose(viewer.path.points[:, :, 0], [[0.0, 0.2]])
    assert len(viewer.positions) == 3

    # A mapper already processing the old submap may finish after tracking resets.
    resume_mapping = threading.Event()

    def delayed_old_map():
        assert resume_mapping.wait(3)
        viewer.update_map(points, colors, segment=0)
        viewer.on_fusion(3, timestamp=3.0, stage="Old map complete", segment=0)

    with ThreadPoolExecutor(max_workers=1) as pool:
        stale = pool.submit(delayed_old_map)
        clock.now = 100
        viewer.on_tracking(5, 5.0, "OK", np.eye(4), segment=1)
        resume_mapping.set()
        stale.result(timeout=3)
    assert viewer.cloud is None and viewer.path is None and len(viewer.positions) == 1
    assert "Tracking segment **1**" in viewer.status.content
    assert "Old map complete" not in viewer.status.content
    assert "Latest fused frame: —" in viewer.status.content
    clock.now = 102
    viewer.on_fusion(1, timestamp=5.0, segment=1)
    viewer.update_map(points + 5, colors, segment=1)
    assert viewer.cloud is not None
    assert "**1** integrated · 0.5 fps" in viewer.status.content


def test_growing_map_frames_trajectory_and_preserves_a_manual_view(viewer, monkeypatch):
    auto, manual = SimpleNamespace(), SimpleNamespace()
    clients = {0: SimpleNamespace(camera=auto), 1: SimpleNamespace(camera=manual)}
    monkeypatch.setattr(viewer.server, "get_clients", lambda: clients)
    viewer.configure(
        CameraIntrinsics(96, 72, 85, 85, 47.5, 35.5),
        2,
        "ORB-SLAM3",
        "GlassRecon",
        scene="8a20d62ac0",
    )
    pose = np.eye(4)
    pose[0, 3] = -4
    viewer.on_tracking(1, 0.0, "OK", pose)
    points = np.array([[0, 0, 2], [2, 2, 4]], dtype=np.float32)
    colors = np.full(points.shape, 100, dtype=np.uint8)
    viewer.update_map(points, colors)
    np.testing.assert_allclose(auto.look_at, [-1, 1, 2])
    eye = np.asarray(auto.position) - auto.look_at
    eye /= np.linalg.norm(eye)
    # View the window side from above with the room vertical upright.
    assert eye[0] > 0.4 and eye[2] > 0.4
    elevation = np.degrees(np.arcsin(eye @ auto.up_direction))
    assert 30 < elevation < 36
    manual.position = (10, 2, -1)
    viewer.update_map(points * 4, colors)
    np.testing.assert_allclose(auto.look_at, [2, 4, 8])
    np.testing.assert_allclose(manual.position, [10, 2, -1])
    np.testing.assert_allclose(manual.look_at, [-1, 1, 2])


def test_first_cloud_respects_a_manual_drag_and_explicit_pivot(viewer, monkeypatch):
    auto, dragged, picked = (SimpleNamespace() for _ in range(3))
    clients = {i: SimpleNamespace(camera=cam) for i, cam in enumerate((auto, dragged, picked))}
    monkeypatch.setattr(viewer.server, "get_clients", lambda: clients)
    viewer.on_tracking(1, 0.0, "OK", np.eye(4))
    initial = np.asarray(dragged.position)
    dragged.position = initial + [0.001, 0, 0]
    viewer._manual_clients.add(2)
    points = np.array([[1, 2, 3], [2, 3, 4]], dtype=np.float32)
    viewer.update_map(points, np.full(points.shape, 128, dtype=np.uint8))
    np.testing.assert_allclose(dragged.position, initial + [0.001, 0, 0])
    np.testing.assert_allclose(picked.position, initial)
    np.testing.assert_allclose(auto.look_at, [1, 1.5, 2])


def test_pick_visible_surface_for_orbit(viewer):
    # Two dots overlap at this pixel. A third lies behind the eye.
    points = np.array([[0.001, 0, 4], [0.002, 0, 2], [0, 0, -1]], dtype=np.float32)
    viewer.update_map(points, np.zeros(points.shape, dtype=np.uint8))
    camera = SimpleNamespace(position=(0, 0, 0), look_at=(1, 0, 3), image_height=800, fov=1.0)
    event = SimpleNamespace(
        client_id=4,
        client=SimpleNamespace(camera=camera),
        ray_origin=camera.position,
        ray_direction=(0, 0, 1),
    )
    viewer._pick_orbit_center(event)
    np.testing.assert_allclose(camera.look_at, points[1])
    assert camera.position == (0, 0, 0) and 4 in viewer._manual_clients

    event.ray_direction = (1, 0, 0)
    viewer._pick_orbit_center(event)
    np.testing.assert_allclose(camera.look_at, points[1])

    viewer.cloud.visible = False
    camera.look_at = (0, 0, 1)
    event.ray_direction = (0, 0, 1)
    viewer._pick_orbit_center(event)
    assert camera.look_at == (0, 0, 1)


def test_placed_submaps_share_one_cloud_and_keep_manual_view(viewer):
    viewer.configure(
        CameraIntrinsics(96, 72, 85, 85, 47.5, 35.5),
        5,
        "ORB-SLAM3",
        "GlassRecon",
        scene="abc",
        scene_label="Apartment B (abc)",
    )
    first = np.eye(4)
    viewer.begin_submap(0, first)
    viewer.on_tracking(1, 1, "OK", first, segment=0)
    moved = first.copy()
    moved[0, 3] = 1
    viewer.on_tracking(2, 2, "OK", moved, segment=0)
    cloud = np.array([[0, 0, 1], [1, 0, 1]], dtype=np.float32)
    rgb = np.zeros(cloud.shape, dtype=np.uint8)
    viewer.update_map(cloud, rgb, segment=0)
    cloud_handle = viewer.cloud
    viewer._manual_clients.add(17)
    viewer.on_tracking(3, 3, "LOST", None, segment=0)

    placement = np.array([[0.0, -1, 0, 6], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    viewer.begin_submap(1, placement)
    viewer.on_tracking(4, 4, "OK", first, segment=1)
    np.testing.assert_array_equal(viewer.camera.position, [6, 0, 0])
    np.testing.assert_array_equal(viewer.rotation, np.eye(3))
    viewer.on_tracking(5, 5, "OK", moved, segment=1)
    viewer.update_map(cloud, rgb, segment=1)
    np.testing.assert_array_equal(
        viewer.path.points, [[[0, 0, 0], [1, 0, 0]], [[6, 0, 0], [6, 1, 0]]]
    )
    viewer.on_fusion(2, segment=1)
    # The old mapper's final flush must update only its own batch of points.
    viewer.update_map(cloud + [1, 0, 0], rgb, segment=0)
    viewer.on_fusion(3, stage="Finishing old segment", segment=0)
    np.testing.assert_array_equal(viewer.cloud.points, [[1, 0, 1], [2, 0, 1], [6, 0, 1], [6, 1, 1]])
    assert viewer.cloud is cloud_handle and 17 in viewer._manual_clients
    assert (
        "Apartment B (abc)" in viewer.status.content and "reference poses" in viewer.status.content
    )
    assert (
        "**5** integrated" in viewer.status.content and "Finishing old" not in viewer.status.content
    )
    viewer.update_map(np.repeat(cloud, 10, axis=0), np.repeat(rgb, 10, axis=0), segment=1)
    assert len(viewer.cloud.points) <= viewer.max_points


def test_unplaced_submap_keeps_last_scene_until_a_reference_arrives(viewer):
    pose = np.eye(4)
    cloud = np.array([[1.0, 0, 1]])
    rgb = np.array([[1, 2, 3]], dtype=np.uint8)
    viewer.begin_submap(0, pose)
    viewer.on_tracking(1, 1, "OK", pose, segment=0)
    viewer.update_map(cloud, rgb, segment=0)
    viewer.begin_submap(1, None)
    viewer.on_tracking(2, 2, "OK", pose, segment=1)
    viewer.update_map(cloud * 9, rgb, segment=1)
    assert "No shared reference pose" in viewer.status.content
    assert viewer.camera.visible is False and len(viewer.positions) == 1
    np.testing.assert_array_equal(viewer.cloud.points, cloud)

    placed = pose.copy()
    placed[1, 3] = 3
    viewer.begin_submap(1, placed)
    viewer.on_tracking(3, 3, "OK", pose, segment=1)
    viewer.update_map(cloud, rgb, segment=1)
    np.testing.assert_array_equal(viewer.cloud.points, [[1, 0, 1], [1, 3, 1]])
    assert viewer.camera.visible and viewer.path is None
    viewer._reset_replay()
    assert not viewer._placements and not viewer._display_clouds and viewer.cloud is None


def test_reference_replay_status_labels_pose_input(viewer):
    viewer.configure(
        CameraIntrinsics(96, 72, 85, 85, 47.5, 35.5),
        2,
        "Dataset reference (poses.txt)",
        "Raw",
        scene_label="Apartment B",
        reference_trajectory=True,
    )
    viewer.on_tracking(1, 1.0, "Reference pose", np.eye(4))
    viewer.on_tracking(2, 2.0, "Missing pose", None)
    status = viewer.status.content
    assert "Trajectory source: **Dataset reference (poses.txt)**" in status
    assert "Pose input: **Missing pose**" in status and "Missing poses: 1" in status
    assert "Tracking segment" not in status


def test_live_rgbd_uses_matched_metric_depth_and_rejects_stale_images(viewer):
    sensor = np.full((4, 6), 2.0, dtype=np.float32)
    sensor[0, 0] = np.nan
    rgb = np.full((4, 6, 3), 57, dtype=np.uint8)
    recovered = sensor.copy()
    recovered[0, 0] = 2.0
    viewer.configure(CameraIntrinsics(6, 4, 5, 5, 3, 2), 3, "ORB", "GlassRecon")
    assert not viewer._preview_folder.visible
    viewer.on_input_rgbd(rgb, sensor, 10.0, segment=0)
    input_image = viewer._preview_images[False]
    assert viewer._preview_folder.visible and input_image.visible
    np.testing.assert_array_equal(input_image.image[:, :6], rgb)
    np.testing.assert_array_equal(input_image.image[0, 6], np.zeros(3))
    assert "10.000 s" in input_image.label

    viewer.on_tracking(1, 10.0, "OK", np.eye(4), segment=0)
    viewer.on_input_rgbd(rgb + 1, sensor, 10.5, segment=0)
    viewer.on_fused_rgbd(rgb, sensor, recovered, 10.0, segment=0)
    fused_image = viewer._preview_images[True]
    assert "10.500 s" in input_image.label and "10.000 s" in fused_image.label
    np.testing.assert_array_equal(fused_image.image[:, :6], rgb)
    np.testing.assert_array_equal(fused_image.image[1, 6:12], fused_image.image[1, 12:])
    assert np.any(fused_image.image[0, 12]) and not np.any(fused_image.image[0, 6])
    viewer.on_fused_rgbd(rgb, sensor, recovered, 9.0, segment=0)
    assert "10.000 s" in fused_image.label

    viewer.on_tracking(2, 10.5, "OK", np.eye(4), segment=1)
    assert not viewer._preview_folder.visible and not fused_image.visible
    viewer.on_fused_rgbd(rgb, sensor, recovered, 10.5, segment=0)
    assert not viewer._preview_folder.visible
    viewer.on_input_rgbd(rgb, sensor, 11.0, segment=1)
    viewer.on_fused_rgbd(rgb, sensor, None, 11.0, segment=1)
    assert input_image.visible and not fused_image.visible
    viewer._reset_replay()
    viewer.on_input_rgbd(rgb, sensor, 11.5, segment=1)
    assert not viewer._preview_folder.visible
