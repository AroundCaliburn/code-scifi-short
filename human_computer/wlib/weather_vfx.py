"""NumPy weather primitives adapted to meter space and authored 24 fps.

Midpoint branching, particle flutter and lens optics are adapted from
CK42BB/procedural-weather-threejs (Kingsley, MIT). Independent mid/high
discharge layers and storm-driven squalls follow HangyBoi/Piece-of-Dynamic-Weather.
"""
# MIT License
# Copyright (c) 2026 Kingsley
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from functools import lru_cache

import numpy as np


def smoothstep(low, high, value):
    t = np.clip((value - low) / (high - low), 0., 1.)
    return t * t * (3. - 2. * t)


def _arc(start, end, rng, depth, jitter):
    path = np.linspace(start, end, 4)
    path[1:-1, :2] += rng.uniform(-.4, .4, (2, 2)) * jitter
    for _ in range(max(0, depth)):
        count = len(path) - 1
        fraction = rng.uniform(.4, .6, (count, 1))
        midpoint = path[:-1] + np.diff(path, axis=0) * fraction
        midpoint[:, :2] += rng.uniform(-jitter, jitter, (count, 2))
        refined = np.empty((2 * count + 1, 3))
        refined[::2], refined[1::2] = path, midpoint
        path = refined
        jitter *= .6
    return path


def _fork_indices(path, rng, probability, limit, first):
    directions = np.diff(path, axis=0)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    curvature = np.linalg.norm(np.diff(directions, axis=0), axis=1)
    sections = np.array_split(np.arange(max(2, first), len(path) - 3), limit)
    for section in sections:
        selected = section[rng.random(len(section)) < probability]
        if selected.size:
            yield selected[np.argmax(curvature[selected - 1])]


def generate_bolt_tree(start, end, rng, generations=6, jitter=55., branch_prob=.32, *,
                       fork_from=.36):
    """Build a descending trunk, leaders and tendrils with no rising segments."""
    trunk = _arc(start, end, rng, generations, jitter)
    leaders, streamers = [], []
    heading = np.asarray(end) - start
    azimuth = np.arctan2(heading[1], heading[0])

    def descending_fork(origin, drop, bearing, depth, roughness):
        reach = drop * np.tan(np.radians(rng.uniform(20., 50.)))
        tip = origin + (reach * np.cos(bearing), reach * np.sin(bearing), -drop)
        return _arc(origin, tip, rng, depth, roughness)

    for i, joint in enumerate(_fork_indices(trunk, rng, branch_prob, 8, int(len(trunk) * fork_from))):
        origin = trunk[joint]
        drop = (origin[2] - end[2]) * rng.uniform(.30, .56)
        bearing = azimuth + np.pi * (i % 2) + rng.uniform(-.65, .65)
        leader = descending_fork(origin, drop, bearing, generations - 2, jitter * .4)
        leaders.append(leader)
        for k, node in enumerate(_fork_indices(leader, rng, branch_prob, 3, 3)):
            drop = (leader[node, 2] - leader[-1, 2]) * rng.uniform(.19, .42)
            streamers.append(descending_fork(leader[node], drop, bearing + (-1.)**k * .59,
                                             generations - 3, jitter * .16))
    return (trunk,), tuple(leaders), tuple(streamers)


def tube_geometry(path, base, tip, sides=6):
    """Welded tapered rings for both the hot filament and its coaxial corona."""
    tangent = np.gradient(path, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    ref = np.where((abs(tangent[:, 0]) < .92)[:, None], (1., 0., 0.), (0., 1., 0.))
    normal = np.cross(tangent, ref)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    bitangent = np.cross(tangent, normal)
    angle = np.arange(sides) * (2. * np.pi / sides)
    cross_section = normal[:, None] * np.cos(angle)[None, :, None] + bitangent[:, None] * np.sin(angle)[None, :, None]
    points = path[:, None] + np.linspace(base, tip, len(path))[:, None, None] * cross_section
    ring = np.arange(len(path) * sides).reshape(-1, sides)
    following = np.roll(ring, -1, axis=1)
    faces = np.stack((ring[:-1], following[:-1], following[1:], ring[1:]), axis=-1)
    return points.reshape(-1, 3), faces.reshape(-1, 4)


def snow_flutter(time, seed, phase, amplitude):
    """Dual-frequency cross-wind flutter of individually seeded flakes."""
    x = np.sin(time * (1.5 + seed * 2.) + phase)
    y = .7 * np.cos(time * (1. + seed * 1.5) + phase * 2.)
    z = .22 * np.sin(time * (1.2 + seed) + phase * 1.6)
    return np.column_stack((x, y, z)) * amplitude[:, None]


def rain_squall(points, time, wind):
    """Advect two crossed bands of coherent rain density in world coordinates."""
    xyz = points - time * np.asarray(wind) * .34
    phase = xyz @ (.12, .098, .057) + .78 * np.sin(xyz @ (.033, -.085, .16) - time * 1.4)
    return .38 + .62 * smoothstep(-.67, .70, np.sin(phase))


def rain_spindle():
    """Single folded UV ribbon, tail to fuller glinting head along local +Z."""
    v = np.array((0., .11, .25, .43, .61, .74, .85, .94, 1.))
    radius = np.sin(np.pi * v)**.77 * (.42 + 1.48 * v**2)
    radius /= radius.max()
    points, uv = [(0., 0., -.5)], [(.5, 0.)]
    for u, width in zip(v[1:-1], radius[1:-1]):
        points.extend(((-width, 0., u - .5), (0., .27 * width, u - .5), (width, 0., u - .5)))
        uv.extend(((0., u), (.5, u), (1., u)))
    points.append((0., 0., .5))
    uv.append((.5, 1.))
    faces = [(0, 1, 2), (0, 2, 3)]
    for row in range(len(v) - 3):
        a = 1 + 3 * row
        faces.extend(((a, a + 3, a + 4, a + 1), (a + 1, a + 4, a + 5, a + 2)))
    a = len(points) - 4
    faces.extend(((a, a + 3, a + 1), (a + 1, a + 3, a + 2)))
    return points, faces, np.asarray(uv, dtype=np.float32)


def _noise(x, y):
    ix, iy = np.floor(x), np.floor(y)
    sx, sy = smoothstep(0., 1., x - ix), smoothstep(0., 1., y - iy)

    def corner(dx, dy):
        h = np.sin((ix + dx) * 127.1 + (iy + dy) * 311.7) * 43758.5453
        return h - np.floor(h)

    a = corner(0, 0) * (1. - sx) + corner(1, 0) * sx
    b = corner(0, 1) * (1. - sx) + corner(1, 1) * sx
    return a * (1. - sy) + b * sy


@lru_cache(maxsize=3)
def _lens_grid(width, height):
    u = (np.arange(width, dtype=np.float32) + .5) / width
    v = (np.arange(height, dtype=np.float32) + .5) / height
    return u, v, np.maximum(abs(u[None, :] * 2. - 1.), abs(v[:, None] * 2. - 1.))


@lru_cache(maxsize=3)
def _frost_pattern(width, height):
    u, v, _ = _lens_grid(width, height)
    x, y = u[None, :] * 2. - 1., v[:, None] * 2. - 1.
    grain = sum(_noise(x * 9. * 2**i + 3.7, y * 8. * 2**i - 7.) * .5**(i + 1) for i in range(5))
    radial = np.hypot(.86 * x, 1.06 * y) + .42 * (grain - .5)
    # Each corner grows its own curved fan of stems and paired ice needles.
    across = .81 * abs(x) - .57 * abs(y) + .22 * grain
    along = .48 * abs(x) + .93 * abs(y) + .11 * grain
    ripple = np.sin(178. * across + 2.8 * np.sin(16. * along))
    fern = np.exp(-9. * abs(ripple))
    needles = np.exp(-9. * abs(np.sin(332. * along - 5.7 * abs(ripple) + 13. * grain)))
    crystal = np.maximum(fern, needles * (.27 + .73 * np.exp(-2.3 * abs(ripple))))
    return radial, smoothstep(.27, .92, abs(x * y)), grain, crystal


@lru_cache(maxsize=1)
def _lens_drops():
    rng = np.random.default_rng(8073)
    cells = rng.uniform(0., 1., (130, 2))
    cells = cells[np.max(abs(2. * cells - 1.), axis=1) >= .72][:24]
    return np.column_stack((cells, rng.uniform(.0045, .019, len(cells)), rng.random(len(cells))))


def lens_weather_plates(size, frame, frost_intensity, wet_intensity):
    """Half-resolution straight RGBA frost, pixel XY displacement and wet rim plates."""
    full_width, full_height = size
    w, h = (full_width + 1) // 2, (full_height + 1) // 2
    frost, offsets, highlights = (np.zeros((h, w, 4), np.float32) for _ in range(3))
    if frost_intensity <= 0 and wet_intensity <= 0:
        return frost, offsets, highlights

    u, v, edge = _lens_grid(w, h)
    if frost_intensity > 0:
        radial, corner, noise, crystal = _frost_pattern(w, h)
        line = 1.32 - .23 * frost_intensity
        creep = smoothstep(line, line + .25, radial)
        alpha = frost_intensity * creep * (.32 + .68 * corner) * (.082 + .19 * crystal + .13 * noise)
        sparkle = .07 * crystal * np.maximum(0., np.sin(noise * 53. + frame * .023))
        frost[..., :3] = np.array((.63, .78, .96)) + sparkle[..., None]
        frost[..., 3] = np.minimum(alpha, .34)

    if wet_intensity > 0:
        aspect = full_width / full_height
        for i, (px, py, radius, seed) in enumerate(_lens_drops()):
            life = (frame / (110. + 58. * seed) + seed) % 1.
            running = i % 6 == 0
            speed = .13 if running else .011
            py -= speed * life
            ry = radius * ((1.68 + .63 * seed) if running else (.82 + .65 * seed))
            rx = radius / aspect
            ix = slice(np.searchsorted(u, px - rx), np.searchsorted(u, px + rx, "right"))
            iy = slice(np.searchsorted(v, py - ry), np.searchsorted(v, py + ry, "right"))
            dx = (u[ix][None, :] - px) / rx
            dy = (v[iy][:, None] - py) / ry
            d = np.hypot(dx, dy)
            envelope = smoothstep(.04, .18, life) * (1. - smoothstep(.78, .99, life))
            margin = edge[iy, ix]
            coverage = wet_intensity * envelope * smoothstep(.60, .85, margin)
            # The gradient of a rounded water cap displaces both axes and vanishes at the rim.
            refraction = np.maximum(1. - d**2, 0.)**2 * coverage * (.0046 + .0024 * seed)
            offsets[iy, ix, 0] += dx * refraction * full_width / aspect
            offsets[iy, ix, 1] += dy * refraction * full_height
            sheen = smoothstep(1., .38, d) * (.72 + .28 * smoothstep(-.75, .8, dy))
            alpha = .047 * sheen * coverage * smoothstep(.75, .94, margin)
            highlights[iy, ix, 3] = np.maximum(highlights[iy, ix, 3], alpha)
        highlights[..., :3] = (.33, .46, .63)
    return frost, offsets, highlights
