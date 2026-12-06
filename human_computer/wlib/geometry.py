"""Shared indexed primitives for the Qin assets."""
from pathlib import Path
import sys

import numpy as np

_TOOLKIT = Path(__file__).resolve().parents[2] / ".agents/skills/code-scifi-short/scripts"
sys.path.insert(0, str(_TOOLKIT))
from mesh_builder import MeshBuilder, R, S, T, frame_from_axis  # noqa: E402


def rings(builder, sections, material):
    """Connect consistently wound cross sections and close both ends."""
    sections = np.asarray(sections)
    levels, sides, _ = sections.shape
    faces = [tuple(range(sides - 1, -1, -1))]
    for level in range(levels - 1):
        row = level * sides
        for i in range(sides):
            j = (i + 1) % sides
            faces.append((row + i, row + j, row + sides + j, row + sides + i))
    faces.append(tuple(range((levels - 1) * sides, levels * sides)))
    builder.add(sections.reshape(-1, 3), faces, material)


def section(x, y, z, width, depth, chamfer=0.0):
    w, d = width / 2, depth / 2
    if chamfer == 0:
        return [(x-w, y-d, z), (x+w, y-d, z), (x+w, y+d, z), (x-w, y+d, z)]
    return [(x+a, y+b, z) for a, b in (
        (-w+chamfer, -d), (w-chamfer, -d), (w, -d+chamfer), (w, d-chamfer),
        (w-chamfer, d), (-w+chamfer, d), (-w, d-chamfer), (-w, -d+chamfer),
    )]


def bevel_box(builder, size, center, bevel, material, transform=None):
    x, y, z = center
    w, d, h = size
    b = min(bevel, w * 0.24, d * 0.24, h * 0.24)
    sections = np.array([
        section(x, y, z + level, w - inset, d - inset, b)
        for level, inset in ((-h/2, b), (-h/2+b, 0), (h/2-b, 0), (h/2, b))
    ])
    if transform is not None:
        sections = sections @ transform[:3, :3].T + transform[:3, 3]
    rings(builder, sections, material)


def oval(builder, center, radius, material, sides=12, levels=7, transform=None):
    angles = np.arange(sides) * (2 * np.pi / sides)
    bands = np.linspace(-np.pi / 2, np.pi / 2, levels + 1)[1:-1]
    x, y, z = center
    rx, ry, rz = radius
    vertices = [(x, y, z - rz)]
    for band in bands:
        vertices.extend(zip(x + rx * np.cos(angles) * np.cos(band),
                            y + ry * np.sin(angles) * np.cos(band),
                            np.repeat(z + rz * np.sin(band), sides)))
    vertices.append((x, y, z + rz))
    faces = [(0, 1 + (i + 1) % sides, 1 + i) for i in range(sides)]
    for k in range(len(bands) - 1):
        row = 1 + k * sides
        faces.extend((row + i, row + (i + 1) % sides, row + sides + (i + 1) % sides,
                      row + sides + i) for i in range(sides))
    faces.extend((len(vertices) - 1, len(vertices) - 1 - sides + i,
                  len(vertices) - 1 - sides + (i + 1) % sides) for i in range(sides))
    vertices = np.array(vertices)
    if transform is not None:
        vertices = vertices @ transform[:3, :3].T + transform[:3, 3]
    builder.add(vertices, faces, material)


def cloth(builder, width, length, start, material, sag=0.06, columns=9, rows=4,
          phase=0.0, vertical=True, transform=None):
    """A rippled panel in X/Z, or a hanging standard suspended along X."""
    verts = []
    for row in range(rows + 1):
        v = row / rows
        for column in range(columns + 1):
            u = column / columns
            if vertical:
                xx = width * u
                yy = sag * u * np.sin(u * 9.5 - v * 2.6 + phase)
                zz = length * (1 - v) - sag * (u + 0.3 * u**2)
            else:
                xx = width * u * (1 - 0.10 * v)
                yy = sag * v * np.sin(u * 10 - v * 4 + phase)
                zz = -length * v - sag * np.sin(u * np.pi) * v
            verts.append(np.array(start) + (xx, yy, zz))
    faces = []
    for row in range(rows):
        for column in range(columns):
            a = row * (columns + 1) + column
            faces.append((a, a + 1, a + columns + 2, a + columns + 1))
    if transform is not None:
        verts = np.array(verts) @ transform[:3, :3].T + transform[:3, 3]
    builder.add(verts, faces, material)
