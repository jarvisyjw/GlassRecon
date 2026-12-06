"""Fixed comparison cameras in the ScanNet++ mesh-aligned reference frame."""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class SceneView:
    position: np.ndarray
    look_at: np.ndarray
    up_direction: np.ndarray
    vertical_fov_deg: float
    reference_aspect: float
    fit_points: np.ndarray

    def pose(self, aspect, display_from_reference):
        eye = self.position
        if 0 < aspect < self.reference_aspect:
            # Widen the framing for a narrow canvas, keeping the chosen target and heading.
            back = eye - self.look_at
            distance = np.linalg.norm(back)
            back = back / distance
            right = np.cross(self.up_direction, back)
            right /= np.linalg.norm(right)
            relative = self.fit_points - self.look_at
            depth = relative @ back
            half_width = np.abs(relative @ right) / (
                0.88 * np.tan(np.deg2rad(self.vertical_fov_deg / 2))
            )
            at_reference = np.max(depth + half_width / self.reference_aspect)
            at_aspect = np.max(depth + half_width / aspect)
            eye = eye + back * max(0.0, at_aspect - max(at_reference, distance))
        rotation, translation = display_from_reference[:3, :3], display_from_reference[:3, 3]
        return (
            rotation @ eye + translation,
            rotation @ self.look_at + translation,
            rotation @ self.up_direction,
        )


@lru_cache(maxsize=1)
def _views():
    data = json.loads(Path(__file__).with_name("scene_views.json").read_text())
    return {
        key: SceneView(
            np.array(view["position"]),
            np.array(view["look_at"]),
            np.array(view["up_direction"]),
            view["vertical_fov_deg"],
            view["reference_aspect"],
            np.array(view["fit_points"]),
        )
        for key, view in data.items()
    }


def scene_view(scene):
    return _views().get(scene) if scene is not None else None
