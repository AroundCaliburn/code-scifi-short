"""Continuous C² trajectory in meters, with lens lengths for a 36 mm sensor."""
from dataclasses import dataclass

import numpy as np

from sim.stage_layout import ANCHORS, FADE_START, FPS, FRAME_COUNT, HERO_GATE, display_height
from wlib.pyramid import DISPLAY_BRAZIER

RESOLUTION = 1280, 720
SENSOR_WIDTH = 36.0
CLIP_START, CLIP_END = 0.055, 46_000.0

# The avenue runs north (+Y). The command platform is centered at (0, 585).
# Frame, camera XYZ, aim XYZ, focal length in mm.
_KEYS = (
    (0, (-5.8, -36.0, 2.48), (-13.0, -18.5, 3.20), 50),
    (120, (-5.1, -8.8, 2.63), (-13.0, 3.0, 3.36), 36),
    (207, (-7.7, 19.6, 5.0), (-4.0, 43.0, 2.9), 29),
    (288, (-12.8, 47.5, 13.7), (2.0, 98.0, 9.0), 24),
    (420, (-9.4, 178.4, 12.25), (10.0, 213.0, 8.9), 24),
    (528, (-21.0, 317.0, 18.2), (12.0, 371.0, 11.1), 24),
    (576, (-51.0, 360.0, 35.0), (2.0, 481.0, 33.0), 26),
    (720, (-205.0, 428.0, 91.0), (-11.0, 577.0, 39.0), 27),
    (864, (-235.0, 110.0, 215.0), (0.0, 690.0, 32.0), 28),
    (1020, (-138.0, -680.0, 340.0), (0.0, 950.0, 20.0), 29),
    (1151, (-168.0, -880.0, 435.0), (0.0, 1120.0, 14.0), 29),
)
_TIMES = np.array([row[0] for row in _KEYS])
_VALUES = np.array([[*p, *aim, lens] for _, p, aim, lens in _KEYS])
_SECANTS = np.diff(_VALUES, axis=0) / np.diff(_TIMES)[:, None]
_VELOCITY = np.zeros_like(_VALUES)
_VELOCITY[0], _VELOCITY[-1] = 0.64 * _SECANTS[0], 0.55 * _SECANTS[-1]
for k, (left, right) in enumerate(zip(_SECANTS, _SECANTS[1:]), start=1):
    same_sign = left * right > 0
    _VELOCITY[k, same_sign] = (
        2 * left[same_sign] * right[same_sign] / (left[same_sign] + right[same_sign])
    )
# Retain the incoming vertical aim tangent of the cavalry pass at f576.
_VELOCITY[np.searchsorted(_TIMES, 576), 5] = 0.19623655913978494


def wind_angles(frame):
    """Rock-steady cinema crane orientation (zero artificial handheld wobble)."""
    return np.zeros(3, dtype=np.float64)


@dataclass(frozen=True)
class CameraPose:
    location: tuple
    target: tuple
    lens: float
    wind: tuple = (0., 0., 0.)

    def vertical_fov(self, resolution=RESOLUTION):
        return 2 * np.arctan(SENSOR_WIDTH * resolution[1] / (2 * self.lens * resolution[0]))

    def matrices(self, resolution=RESOLUTION):
        """Return camera-to-world and OpenGL projection, in NumPy row order."""
        forward = np.subtract(self.target, self.location)
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, (0.0, 0.0, 1.0))
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        sx, sy, sz = np.sin(self.wind)
        cx, cy, cz = np.cos(self.wind)
        rig_rotation = np.array((
            (cy * cz, sx * sy * cz - cx * sz, cx * sy * cz + sx * sz),
            (cy * sz, sx * sy * sz + cx * cz, cx * sy * sz - sx * cz),
            (-sy, sx * cy, cx * cy),
        ))
        camera = np.eye(4)
        camera[:3, :3] = np.column_stack((right, up, -forward)) @ rig_rotation
        camera[:3, 3] = self.location
        near, far = CLIP_START, CLIP_END
        fy = 1 / np.tan(self.vertical_fov(resolution) / 2)
        projection = np.array([
            [fy * resolution[1] / resolution[0], 0, 0, 0],
            [0, fy, 0, 0],
            [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)],
            [0, 0, -1, 0],
        ])
        return camera, projection


def camera_pose(frame):
    """Quintic Hermite interpolation with matching velocity and acceleration."""
    if not -1 <= frame <= FRAME_COUNT:
        raise ValueError(f"Shutter samples must be between -1 and {FRAME_COUNT}")
    i = int(np.clip(np.searchsorted(_TIMES, frame, side="right") - 1, 0, len(_KEYS) - 2))
    span = _TIMES[i + 1] - _TIMES[i]
    u = (frame - _TIMES[i]) / span
    end = u**3 * (10 + u * (-15 + 6 * u))
    start_tangent = u * (1 + u**2 * (-6 + u * (8 - 3 * u)))
    end_tangent = u**3 * (-4 + u * (7 - 3 * u))
    values = (
        (1 - end) * _VALUES[i] + end * _VALUES[i + 1]
        + span * (start_tangent * _VELOCITY[i] + end_tangent * _VELOCITY[i + 1])
    )
    return CameraPose(tuple(values[:3]), tuple(values[3:6]), float(values[6]), tuple(wind_angles(frame)))


def focus_settings(frame, pose):
    """Return optical-axis distance and f-stop through the pull away from the court."""
    camera = np.asarray(pose.location)
    aim = np.asarray(pose.target) - camera
    target_distance = float(np.linalg.norm(aim))
    axis = aim / target_distance
    centers = np.array([(x, y, display_height(x) + 1.60) for x, y in HERO_GATE])
    gate_distance = max(1.4, float(np.median((centers - camera) @ axis)))
    t = float(np.clip((frame - 140) / 94, 0, 1))
    follow = t**3 * (10 + t * (-15 + 6 * t))
    distance = (1 - follow) * gate_distance + follow * target_distance
    t, release = np.clip(((frame - 126) / 18, (frame - 148) / 19), 0, 1)
    rack = .91 * (t * t * (3 - 2 * t)) * (1 - release * release * (3 - 2 * release))
    hearth = np.asarray(DISPLAY_BRAZIER) + (0, 0, 1.14)
    pot_distance = max(1.5, float((hearth - camera) @ axis))
    depth = float(np.clip((frame - 280) / 310, 0, 1))
    depth = depth**3 * (10 + depth * (-15 + 6 * depth))
    aperture = 2.4 * (5.6 / 2.4)**follow * (13.5 / 5.6)**depth
    return distance + rack * (pot_distance - distance), aperture + .32 * rack


def picture_fade(frame):
    t = float(np.clip((frame - FADE_START) / (FRAME_COUNT - 1 - FADE_START), 0, 1))
    return 1 - t * t * (3 - 2 * t)
