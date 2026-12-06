import json
import socket
from importlib.resources import files
from types import SimpleNamespace

import numpy as np
import pytest

from glassrecon.data import CameraIntrinsics
from glassrecon.scene_views import scene_view
from glassrecon.viewer import LiveReconstructionViewer


def test_packaged_views_fit_the_same_points_on_wide_and_narrow_screens():
    presets = json.loads(files("glassrecon").joinpath("scene_views.json").read_text())
    assert set(presets) == {
        "08bd80ce2a",
        "0a76e06478",
        "1b379f1114",
        "33f78338cd",
        "45ba9ea301",
        "511061232",
        "791a5c253d",
        "7f68c514bd",
        "8a20d62ac0",
        "c0f5742640",
        "fd361ab85f",
    }
    assert scene_view("custom-recording") is None
    for name, raw in presets.items():
        view = scene_view(name)
        points = np.asarray(raw["fit_points"])
        targets = []
        for aspect in [1.8, 0.89, 0.6]:
            eye, target, up = view.pose(aspect, np.eye(4))
            front = target - eye
            front /= np.linalg.norm(front)
            right = np.cross(front, up)
            right /= np.linalg.norm(right)
            camera_up = np.cross(right, front)
            relative = points - eye
            z = relative @ front
            assert (z > 0).all(), name
            tangent = np.tan(np.deg2rad(raw["vertical_fov_deg"]) / 2)
            assert np.max(np.abs((relative @ right) / (z * tangent * aspect))) <= 1.0001, name
            assert np.max(np.abs((relative @ camera_up) / (z * tangent))) <= 1.0001, name
            targets.append(target)
        np.testing.assert_allclose(targets, np.repeat(targets[:1], len(targets), axis=0))


def test_all_camera_vectors_transform_to_the_orb_display_frame():
    view = scene_view("0a76e06478")
    transform = np.array([[0, 0, 1, 3], [1, 0, 0, -2], [0, 1, 0, 4], [0, 0, 0, 1]])
    initial_eye, initial_target, initial_up = view.pose(1.4, np.eye(4))
    eye, target, up = view.pose(1.4, transform)
    np.testing.assert_allclose(eye, transform[:3, :3] @ initial_eye + transform[:3, 3])
    np.testing.assert_allclose(target, transform[:3, :3] @ initial_target + transform[:3, 3])
    np.testing.assert_allclose(up, transform[:3, :3] @ initial_up)


def test_live_fixed_view_survives_different_cloud_extents_and_manual_orbit(monkeypatch):
    pytest.importorskip("viser")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    viewer = LiveReconstructionViewer(host="127.0.0.1", port=port)
    camera = SimpleNamespace(aspect=1.5, image_width=900, image_height=600)
    monkeypatch.setattr(
        viewer.server, "get_clients", lambda: {7: SimpleNamespace(client_id=7, camera=camera)}
    )
    intrinsics = CameraIntrinsics(96, 72, 85, 85, 47.5, 35.5)
    try:
        scene = "0a76e06478"
        view = scene_view(scene)
        for source, scale in [("sensor", 10.0), ("GlassRecon", 1.0)]:
            viewer.configure(
                intrinsics, 2, "dataset", source, scene=scene, reference_trajectory=True
            )
            eye, target, _ = view.pose(1.5, np.eye(4))
            np.testing.assert_allclose(camera.position, eye)
            np.testing.assert_allclose(camera.look_at, target)
            viewer.on_tracking(1, 1.0, "Reference", np.eye(4), segment=0)
            xyz = np.array([[-2, -3, -1], [1, 3, 2]], dtype=np.float32) * scale
            rgb = np.full(xyz.shape, 70, dtype=np.uint8)
            viewer.update_map(xyz, rgb, segment=0)
            np.testing.assert_allclose(camera.position, eye)
            np.testing.assert_allclose(camera.look_at, target)
            camera.position = [1, 2, 3]
            camera.look_at = [4, 5, 6]
            viewer.update_map(xyz * 2, rgb, segment=0)
            np.testing.assert_allclose(camera.position, [1, 2, 3])
            np.testing.assert_allclose(camera.look_at, [4, 5, 6])
    finally:
        viewer.stop()
