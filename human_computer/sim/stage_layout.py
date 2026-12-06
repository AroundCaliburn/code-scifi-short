"""Meter-space layout shared by set construction, circuit addressing and camera checks."""
from dataclasses import dataclass
from math import pi

import numpy as np

FPS = 24
FRAME_COUNT = 1152
BEAT_STARTS = (0, 288, 576, 864, FRAME_COUNT)
ANCHORS = (120, 420, 720, 1020)
FADE_START = 1116

PYRAMID_CENTER = (0.0, 585.0)
PYRAMID_HALF = 132.0
PYRAMID_ROWS = 35
PYRAMID_TREAD = 2.68
PYRAMID_RISE = 1.83
PYRAMID_TOP = PYRAMID_ROWS * PYRAMID_RISE
PYRAMID_INNER_HALF = PYRAMID_HALF - PYRAMID_ROWS * PYRAMID_TREAD
HERO_GATE = ((-12.1, -1.25), (-12.1, 2.15), (-15.1, 4.45))
DISPLAY_ROWS = 18
DISPLAY_X = -12.1
DISPLAY_DEPTH = 3.0
DISPLAY_RISE = 1.22
DISPLAY_Y = (-47.0, 48.0)
PIT_DEPTH = 5.8
CAUSEWAY_WIDTH = 14.5
CAUSEWAY_DECK = 8.4
CROSS_BUSES = (187.5, 309.5)


@dataclass(frozen=True)
class Pit:
    x: float
    y: float
    width: float = 172.0
    depth: float = 92.0

    @property
    def bounds(self):
        return (self.x - self.width / 2, self.x + self.width / 2,
                self.y - self.depth / 2, self.y + self.depth / 2)


PITS = tuple(Pit(x, y) for y in (126.5, 248.5, 370.5) for x in (-219.0, 0.0, 219.0))
PYLONS = ((-157, 453, 75), (157, 453, 75), (-180, 641, 92), (180, 641, 92),
          (-338, 202, 79), (339, 202, 74), (-346, 398, 90), (347, 398, 84),
          (-72, 55, 43), (-78, -36, 35), (-292, 773, 95), (302, 840, 97))


def deck_height(y):
    return CAUSEWAY_DECK * np.clip((y - 32.0) / 34.0, 0, 1) * np.clip((462.0 - y) / 34, 0, 1)


def display_height(x):
    row = round((DISPLAY_X - x) / DISPLAY_DEPTH)
    return DISPLAY_RISE * (row + 1)


def display_stations():
    positions = []
    for row in range(DISPLAY_ROWS):
        x = DISPLAY_X - DISPLAY_DEPTH * row
        for y in np.arange(DISPLAY_Y[0] + 1.5, DISPLAY_Y[1] - 1.0, 1.96):
            if any(abs(hx - x) < 0.6 and abs(hy - y) < 1.6 for hx, hy in HERO_GATE):
                continue
            if -21.0 < y < -18.0 or 28.2 < y < 31.6:
                continue
            positions.append((x, y, display_height(x), pi / 2))
    return np.asarray(positions, dtype=np.float32)


def pyramid_stations():
    positions = []
    for row in range(PYRAMID_ROWS):
        radius = PYRAMID_HALF - (row + 0.5) * PYRAMID_TREAD
        height = (row + 1) * PYRAMID_RISE
        for across in np.arange(-radius + 2.1, radius - 1.7, 1.56):
            if abs(across) < 6.5 or abs(abs(across) - 39) < 1.45 or abs(abs(across) - 75) < 1.32:
                continue
            positions.extend(((across, PYRAMID_CENTER[1] - radius, height, 0),
                              (across, PYRAMID_CENTER[1] + radius, height, pi),
                              (-radius, PYRAMID_CENTER[1] + across, height, -pi / 2),
                              (radius, PYRAMID_CENTER[1] + across, height, pi / 2)))
    return np.asarray(positions, dtype=np.float32)


def pit_stations():
    positions = []
    for index, pit in enumerate(PITS):
        x0, x1, y0, y1 = pit.bounds
        x, y = np.meshgrid(np.arange(x0 + 7.9, x1 - 7.0, 2.0), np.arange(y0 + 7.0, y1 - 7.0, 2.3))
        keep = ((x - x0 + 1) % 25.0 > 2.7) & ((y - y0) % 24.0 > 3.2)
        keep &= (np.abs(x) > CAUSEWAY_WIDTH * 0.5 + 2.1)
        positions.append(np.column_stack((x[keep], y[keep], np.full(keep.sum(), -PIT_DEPTH),
                                         np.full(keep.sum(), 0 if index % 2 else 0.21))))
    return np.concatenate(positions).astype(np.float32)
