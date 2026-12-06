from unittest.mock import Mock

import numpy as np
import pytest

from glassrecon.data import matrix_quaternion
from glassrecon.live import _SubmapPlacement
from glassrecon.orb_stream import OrbPose


def pose(x, y, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, 0], [0, 0, 0, 1]])


def track(segment, stamp, matrix):
    return OrbPose(0, stamp, "frame", matrix, segment, "OK")


def write_reference(path, poses):
    np.savetxt(
        path / "poses.txt",
        [[time, *matrix[:3, 3], *matrix_quaternion(matrix[:3, :3])] for time, matrix in poses],
    )


def test_submap_placement_uses_exact_shared_poses_and_remains_rigid(tmp_path):
    base, ref0 = pose(2, 3, 0.2), pose(1, -3, 1.3)
    other, ref1 = pose(-0.3, 1, -1.2), pose(-3, 2, 2.1)
    write_reference(tmp_path, [(0, ref0), (2, ref1), (3, pose(100, 100, -1.5))])
    placement, viewer = _SubmapPlacement(tmp_path), Mock()
    placement.observe(track(0, 0, base), viewer)
    np.testing.assert_array_equal(viewer.begin_submap.call_args.args[1], np.eye(4))

    # A nearby reference cannot anchor the next segment. An exact one later can.
    placement.observe(track(1, 1.99999, other), viewer)
    viewer.begin_submap.assert_called_with(1, None)
    placement.observe(track(1, 2, other), viewer)
    placement.observe(track(1, 3, other), viewer)
    assert viewer.begin_submap.call_count == 3
    assert placement.anchor_times == {0: 0, 1: 2}
    _, placed = viewer.begin_submap.call_args.args
    np.testing.assert_allclose(placed @ other, base @ np.linalg.inv(ref0) @ ref1, atol=1e-12)


@pytest.mark.parametrize("first_has_reference", [None, False])
def test_disconnected_submap_is_unplaced_without_first_reference(tmp_path, first_has_reference):
    if first_has_reference is False:
        write_reference(tmp_path, [(2, pose(10, 15, 2.2))])
    placement, viewer = _SubmapPlacement(tmp_path), Mock()
    placement.observe(track(0, 1, np.eye(4)), viewer)
    placement.observe(track(1, 2, np.eye(4)), viewer)
    viewer.begin_submap.assert_called_with(1, None)
    np.testing.assert_array_equal(placement.transforms[0], np.eye(4))
