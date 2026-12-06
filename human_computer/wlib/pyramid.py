"""Brutalist CPU precinct, carved stone terraces, and imported imperial rooflines."""
from dataclasses import dataclass
from math import pi

import numpy as np

from sim.stage_layout import (CAUSEWAY_DECK, CAUSEWAY_WIDTH, CROSS_BUSES, DISPLAY_DEPTH, DISPLAY_RISE,
                              DISPLAY_ROWS, DISPLAY_X, DISPLAY_Y, PITS, PIT_DEPTH, PYLONS, PYRAMID_CENTER,
                              PYRAMID_HALF, PYRAMID_INNER_HALF, PYRAMID_RISE, PYRAMID_ROWS, PYRAMID_TOP,
                              PYRAMID_TREAD, deck_height)
from .dae_loader import DAE_DIRECTORY, read_dae
from .geometry import MeshBuilder, R, T, bevel_box, cloth, oval, rings, section

STONE, EDGE, SLAB, WOOD, BRONZE, FABRIC, PIT_FLOOR, TREAD = range(8)
DISPLAY_DETAIL_Y = (-17.0, 25.0)
DISPLAY_DETAIL_ROWS = 7
DISPLAY_BRAZIER = (-7.50, .65, 1.47)
DISPLAY_BRAZIER_HEIGHT = 1.16
DISPLAY_PIERS = (-15.4, -6.3, 6.9, 16.7, 23.9)
DISPLAY_BOULDERS = ((-7.42, -15.9, .53), (-7.76, -8.5, .35), (-7.18, 5.6, .47),
                    (-7.67, 13.2, .41), (-7.49, 21.3, .62))


@dataclass(frozen=True)
class Precinct:
    masonry: MeshBuilder
    orbs: tuple
    imports: tuple


def _tower_bases(mesh):
    imports = []
    for i, (x, y, height) in enumerate(PYLONS):
        width, depth = height * 0.42, height * 0.35
        rings(mesh, [section(x, y, z, width * ratio, depth * ratio, 1.25)
                     for z, ratio in ((-0.6, 1.12), (2.1, 1.11), (4.3, 1.0),
                                      (height - 5.4, 0.45), (height - 1.1, 0.51), (height, 0.49))], STONE)
        for z in (2.7, height - 4.5, height - 1.4):
            ratio = 1.04 if z < 10 else 0.50
            bevel_box(mesh, (width * ratio, depth * ratio, 0.80), (x, y, z), 0.25, EDGE)
        imports.append(("han_great_tower.dae", (x, y, height - 0.6), height * 0.24, (i % 4) * pi / 2, 0))
        wx, wy = width * .23, depth * .23
        for sign in (-1, 1):
            bevel_box(mesh, (2 * wx, .85, 1.05), (x, y + sign * wy, height + .36), .14, STONE)
            bevel_box(mesh, (.85, 2 * wy, 1.05), (x + sign * wx, y, height + .36), .14, STONE)
            for dx in np.arange(-wx + .8, wx, 2.75):
                bevel_box(mesh, (1.42, .91, .91), (x + dx, y + sign * wy, height + 1.21), .12, EDGE)
        for k in (-1, 1):
            z = height * 0.74
            bx = x + k * width * 0.15
            start = (bx - 1.16, y - depth * 0.37, z)
            mesh.tube((bx - 1.3, start[1], z), (bx + 1.4, start[1], z), 0.09, BRONZE, seg=7)
            cloth(mesh, 2.3, height * 0.18, start, FABRIC, sag=0.31, columns=7, rows=9, vertical=False)
        for dx in (-wx * .59, wx * .59):
            sx, sy = x + dx - 1.45, y - wy - .54
            _beam(mesh, (sx - .32, sy, height - 1.8), (sx + 3.2, sy, height - 1.8), .18, .18, BRONZE)
            cloth(mesh, 2.9, height * .15, (sx, sy, height - 1.85), FABRIC, sag=.47,
                  columns=6, rows=8, vertical=False)
    return imports


def _display(mesh):
    mid_y = sum(DISPLAY_Y) / 2
    length = DISPLAY_Y[1] - DISPLAY_Y[0]
    for row in range(DISPLAY_ROWS):
        edge = DISPLAY_X + 1.25 - row * DISPLAY_DEPTH
        z = (row + 1) * DISPLAY_RISE
        cx = edge - DISPLAY_DEPTH / 2
        spans = (DISPLAY_Y,) if row >= DISPLAY_DETAIL_ROWS else (
            (DISPLAY_Y[0], DISPLAY_DETAIL_Y[0]), (DISPLAY_DETAIL_Y[1], DISPLAY_Y[1]))
        for low, high in spans:
            center_y = (low + high) / 2
            bevel_box(mesh, (DISPLAY_DEPTH + 0.15, high - low, z + 0.4),
                      (cx, center_y, (z - .4) / 2), .11, STONE)
            bevel_box(mesh, (DISPLAY_DEPTH + 0.12, high - low + .15, .20),
                      (cx, center_y, z - .14), .06, SLAB)
        for y in (-47.0, -19.7, 30.1, 48.0):
            bevel_box(mesh, (DISPLAY_DEPTH + 0.29, 1.19, DISPLAY_RISE + 0.34),
                      (cx, y, z - 0.53), 0.09, EDGE)
        for y in np.arange(DISPLAY_Y[0] + 1.2, DISPLAY_Y[1], 2.62):
            if row < DISPLAY_DETAIL_ROWS and DISPLAY_DETAIL_Y[0] < y < DISPLAY_DETAIL_Y[1]:
                continue
            mesh.box((0.058, 0.056, max(0.3, DISPLAY_RISE - 0.42)), T(edge + .031, y, z - 0.67), mat_id=EDGE)
    bevel_box(mesh, (5.3, length + 3, 1.03), (DISPLAY_X + 3.0, mid_y, 0.52), .15, STONE)
    bevel_box(mesh, (0.47, length + 3, 0.31), (DISPLAY_X + 5.46, mid_y, 1.02), .07, EDGE)


def _hewn_block(mesh, rng, center, size, bevel):
    x, y, z = center
    width, depth, height = size
    jitter = rng.uniform(-1, 1, (8, 2)) * bevel * .43
    slices = []
    for level, inset in ((-height / 2, bevel), (-height / 2 + bevel, 0),
                         (height / 2 - bevel, 0), (height / 2, bevel)):
        ring = np.array(section(x, y, z + level, width - inset, depth - inset, bevel * 1.38))
        ring[:, :2] += jitter * (1 + .42 * inset / bevel)
        slices.append(ring)
    rings(mesh, slices, 0)


def _course_joints(low, high, rng, offset=0.):
    joints = [low]
    edge = low + .91 + offset
    while edge < high - .76:
        joints.append(edge)
        edge += rng.uniform(1.05, 3.1)
    return (*joints, high)


def build_display_foreground():
    """Battered piers, uneven ashlar, an imperial colonnade and a snowbound parapet."""
    rng = np.random.default_rng(472)
    mesh = MeshBuilder()
    low, high = DISPLAY_DETAIL_Y
    middle = (low + high) / 2
    for row in range(DISPLAY_DETAIL_ROWS):
        edge = DISPLAY_X + 1.25 - row * DISPLAY_DEPTH
        cx = edge - DISPLAY_DEPTH / 2
        crest = (row + 1) * DISPLAY_RISE
        bevel_box(mesh, (DISPLAY_DEPTH - .04, high - low, crest + .29),
                  (cx - .033, middle, (crest - .51) / 2), .07, 1)
        floor = crest - DISPLAY_RISE
        for course, (bottom, top) in enumerate(((.015, .455), (.485, .978), (1.002, DISPLAY_RISE))):
            joints = _course_joints(low, high, rng, (course + row % 2) * .25)
            for a, b in zip(joints[:-1], joints[1:]):
                thickness = DISPLAY_DEPTH + (.15 if course == 2 else .055)
                depth = rng.uniform(.028, .051) if course == 2 else rng.uniform(.022, .046)
                ledge = .035 if course == 2 else 0.
                _hewn_block(mesh, rng, (cx + ledge, (a + b) / 2, floor + (bottom + top) / 2),
                            (thickness, b - a - .027, top - bottom), depth)
        for y in DISPLAY_PIERS:
            shaft = edge + .36
            rings(mesh, [section(shaft + dx, y, floor + z, w, d, .12) for dx, z, w, d in
                         ((.12, -.21, 1.56, 2.08), (.07, .13, 1.42, 1.93),
                          (-.11, .96, 1.13, 1.69), (-.18, DISPLAY_RISE + .17, 1.17, 1.74))], 0)
            _hewn_block(mesh, rng, (shaft - .08, y, crest + .08), (1.44, 1.94, .23), .075)
    for i, x in enumerate((-10.98, -9.44, -7.9)):
        joints = _course_joints(low, high, rng, i * .26)
        for a, b in zip(joints[:-1], joints[1:]):
            _hewn_block(mesh, rng, (x, (a + b) / 2, 1.04), (1.52, b - a - .022, .08), .019)

    x, y, top = DISPLAY_BRAZIER
    bevel_box(mesh, (.82, 3.52, .32), (x, y, 1.20), .035, 1)
    for j in range(3):
        _hewn_block(mesh, rng, (x, y + (j - 1) * 1.18, 1.22), (.94, 1.155, .36), .039)
    for j in (-1, 1):
        _hewn_block(mesh, rng, (x, y + j * .90, top - .067), (1.06, 1.77, .134), .04)
    for low, high in ((-17.0, -1.46), (2.76, 25.0)):
        joints = _course_joints(low, high, rng, .42)
        for a, b in zip(joints[:-1], joints[1:]):
            center = (a + b) * .5
            _hewn_block(mesh, rng, (-6.92, center, 1.27), (.76, b - a - .024, .44), .068)
            _hewn_block(mesh, rng, (-6.92, center, 1.52), (.94, b - a - .018, .18), .046)
        for y in np.arange(low + .72, high - .35, 2.34):
            _hewn_block(mesh, rng, (-6.92, y, 1.69), (.88, 1.02, .30), .07)
    for x, y, scale in DISPLAY_BOULDERS:
        angle = rng.uniform(-pi, pi)
        transform = T(x, y, 1.06) @ R("z", angle)
        layers = np.asarray([section(dx, dy, z, w, d, .14) for dx, dy, z, w, d in
                             ((0, 0, -.18, .96, .85), (.02, -.04, .32, 1.63, 1.13),
                              (-.12, .04, .93, 1.04, .71), (.11, -.04, 1.10, .56, .38))]) * scale
        rings(mesh, layers @ transform[:3, :3].T + transform[:3, 3], 0)
    for x, y, height in ((-8.73, -13.3, 4.85), (-9.26, 12.5, 4.73), (-10.12, 22.5, 4.47)):
        _hewn_block(mesh, rng, (x, y, 1.19), (1.09, 1.02, .31), .072)
        _hewn_block(mesh, rng, (x, y, 1.37), (.83, .85, .20), .059)
        mesh.tube((x, y, 1.39), (x, y, height + .18), .13, 2, seg=10)
        mesh.cylinder(.19, .24, T(x, y, height + .16), 3, seg=10)
        mesh.cylinder(.114, .21, T(x, y, height + .35), 3, seg=10)
        _beam(mesh, (x, y - 1.32, height), (x, y + 1.32, height), .13, .17, 2)
        for sign in (-1, 1):
            _beam(mesh, (x, y, height - .52), (x, y + sign * .88, height), .088, .11, 2)
            oval(mesh, (x, y + sign * 1.31, height), (.107, .112, .096), 3, sides=9, levels=3)
        cloth(mesh, 1.86, 2.3, (0, 0, 0), 4, sag=.24, columns=13, rows=16, vertical=False,
              transform=T(x - .06, y - .93, height - .09) @ R("z", pi / 2))
    return mesh


def _snow_field(x, y):
    """Multi-scale wind-carved sastrugi ripples and soft organic snowdrift undulation."""
    # Wind blows diagonally across the terrace; stretch dunes along the gale vector.
    u = 0.85 * x + 0.52 * y
    v = -0.52 * x + 0.85 * y
    macro = (
        0.48 * np.sin(0.24 * u + 0.11 * v + 0.7) * np.cos(0.17 * v - 0.3)
        + 0.32 * np.sin(0.55 * u - 0.38 * v + 1.9)
    )
    ripples = (
        0.16 * np.sin(1.45 * v + 0.42 * np.sin(0.65 * u) + 0.4)
        + 0.09 * np.cos(2.90 * v - 0.85 * u + 1.2)
    )
    return 0.5 + 0.42 * (macro + ripples)


def _add_snow_sheet(mesh, xs, ys, z_grid):
    """Add a closed, smoothly sculpted 3D snowdrift sheet with rounded vertical skirts."""
    nx, ny = len(xs), len(ys)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    top_pts = np.stack((xx, yy, z_grid), axis=-1).reshape(-1, 3)
    # Drop perimeter edge slightly below the stone surface so the snow forms a thick rounded pillow.
    z_bot = np.min(z_grid) - 0.14
    bot_pts = np.stack((xx, yy, np.full_like(z_grid, z_bot)), axis=-1).reshape(-1, 3)
    top_faces = []
    for i in range(nx - 1):
        row = i * ny
        nxt = (i + 1) * ny
        for j in range(ny - 1):
            top_faces.append((row + j, nxt + j, nxt + j + 1, row + j + 1))
    # Stitch the 4 perimeter skirts down to z_bot so there are never thin floating paper edges.
    offset = nx * ny
    for j in range(ny - 1):
        a, b = j, j + 1
        top_faces.append((a, b, offset + b, offset + a))
        c, d = (nx - 1) * ny + j, (nx - 1) * ny + j + 1
        top_faces.append((d, c, offset + c, offset + d))
    for i in range(nx - 1):
        a, b = i * ny, (i + 1) * ny
        top_faces.append((b, a, offset + a, offset + b))
        c, d = i * ny + (ny - 1), (i + 1) * ny + (ny - 1)
        top_faces.append((c, d, offset + d, offset + c))
    mesh.add(np.vstack((top_pts, bot_pts)), top_faces, 0)


def build_display_snowdrifts():
    """High-resolution sculpted 3D snowdrifts blanketing the foreground promenade, steps, and plinth."""
    mesh = MeshBuilder()
    low, high = DISPLAY_DETAIL_Y
    bx, by, btop = DISPLAY_BRAZIER

    # 1. Foreground promenade: deep wind-drifted snow burying all brick seams, banking up against the first riser.
    xs = np.linspace(-11.84, -7.08, 44)
    ys = np.linspace(low - 0.4, high + 0.4, 210)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    drift = _snow_field(xx, yy)
    # Bank thick drifts against the vertical stone riser at x = -11.75 and gently round off at x = -7.08.
    riser_bank = 0.24 * np.exp(-((xx + 11.78) / 0.92) ** 2)
    lip_roll = np.clip((-7.08 - xx) / 0.28, 0.0, 1.0)
    lip_roll = lip_roll * lip_roll * (3.0 - 2.0 * lip_roll)
    depth = (0.12 + 0.14 * drift + riser_bank) * (0.28 + 0.72 * lip_roll)
    for x, y, size in DISPLAY_BOULDERS:
        depth += .29 * size * np.exp(-((xx - x + .36) / .57)**2 - ((yy - y - .43) / .79)**2)
    for y in DISPLAY_PIERS:
        depth += .14 * np.exp(-((xx + 10.61) / .83)**2 - ((yy - y - .49) / 1.25)**2)
    # Warm heat-melt halo right around the blazing bronze cauldron so snow recedes organically near the fire.
    dist_fire = np.hypot(xx - bx, yy - by)
    melt = np.clip((dist_fire - 0.72) / 0.75, 0.0, 1.0)
    melt = melt * melt * (3.0 - 2.0 * melt)
    z_prom = 1.072 + depth * (0.18 + 0.82 * melt) - 0.055 * (1.0 - lip_roll)
    _add_snow_sheet(mesh, xs, ys, z_prom)

    # 2. Every foreground terrace step: pillowy snowdrifts with soft overhanging lips and back-riser banks.
    for row in range(DISPLAY_DETAIL_ROWS):
        edge = DISPLAY_X + 1.25 - row * DISPLAY_DEPTH
        crest = (row + 1) * DISPLAY_RISE
        sxs = np.linspace(edge - DISPLAY_DEPTH - 0.04, edge + 0.09, 16)
        sys = np.linspace(low - 0.2, high + 0.2, 128)
        sxx, syy = np.meshgrid(sxs, sys, indexing="ij")
        sdrift = _snow_field(sxx + row * 1.7, syy - row * 0.9)
        back_bank = 0.20 * np.exp(-((sxx - (edge - DISPLAY_DEPTH)) / 0.55) ** 2)
        front_roll = np.clip((edge + 0.09 - sxx) / 0.22, 0.0, 1.0)
        front_roll = front_roll * front_roll * (3.0 - 2.0 * front_roll)
        sdepth = (0.09 + 0.13 * sdrift + back_bank) * (0.22 + 0.78 * front_roll)
        for y in DISPLAY_PIERS:
            sdepth += .13 * np.exp(-((sxx - edge + .38) / .59)**2 - ((syy - y - .41) / 1.18)**2)
        z_step = crest - 0.015 + sdepth - 0.065 * (1.0 - front_roll)
        _add_snow_sheet(mesh, sxs, sys, z_step)

    # 3. Cauldron plinth cap: thick snow pillows on the outer ends, melted bare right around the hot bowl.
    pxs = np.linspace(bx - 0.54, bx + 0.54, 14)
    pys = np.linspace(by - 1.76, by + 1.76, 44)
    pxx, pyy = np.meshgrid(pxs, pys, indexing="ij")
    pdrift = _snow_field(pxx * 1.4, pyy * 1.4)
    edge_x = np.clip((0.54 - np.abs(pxx - bx)) / 0.14, 0.0, 1.0)
    edge_y = np.clip((1.76 - np.abs(pyy - by)) / 0.18, 0.0, 1.0)
    pillow = (edge_x * edge_y) ** 0.65
    heat = np.clip((np.hypot(pxx - bx, pyy - by) - 0.48) / 0.52, 0.0, 1.0)
    heat = heat * heat * (3.0 - 2.0 * heat)
    z_plinth = btop - 0.015 + (0.07 + 0.12 * pdrift) * pillow * heat - 0.045 * (1.0 - heat)
    _add_snow_sheet(mesh, pxs, pys, z_plinth)
    return mesh


def build_display_hearth():
    """Ash and individual hot coals seated inside the bronze bowl."""
    rng = np.random.default_rng(391)
    fuel = MeshBuilder()
    fuel.cylinder(.334, .026, T(0, 0, .948), 0, seg=24)
    for j in range(57):
        angle, r = rng.uniform(0, 2 * pi), .305 * np.sqrt(rng.random())
        x, y = r * np.cos(angle), r * np.sin(angle)
        radii = rng.uniform((.015, .017, .011), (.056, .047, .030))
        z = .958 + rng.uniform(-.008, .020)
        oval(fuel, (x, y, z), radii, 0, sides=6, levels=3)
        if j % 3 != 0:
            oval(fuel, (x + .012, y - .008, z + .64 * radii[2]),
                 radii * (.58, .58, .61), 1 + int(j % 7 == 0), sides=6, levels=3)
    return fuel


def _arena(mesh):
    for index, pit in enumerate(PITS):
        x0, x1, y0, y1 = pit.bounds
        bevel_box(mesh, (pit.width + 0.2, pit.depth + 0.2, 0.72), (pit.x, pit.y, -PIT_DEPTH - 0.36), 0.13, PIT_FLOOR)
        for side in (-1, 1):
            x, y = (x0 if side < 0 else x1, y0 if side < 0 else y1)
            bevel_box(mesh, (3.6, pit.depth + 4.2, 7.45), (x - 0.45 * side, pit.y, -2.43), .22, STONE)
            bevel_box(mesh, (pit.width + 4.5, 3.6, 7.45), (pit.x, y - 0.45 * side, -2.43), .22, STONE)
            bevel_box(mesh, (4.6, pit.depth + 5.0, .56), (x, pit.y, 1.27), .15, EDGE)
            bevel_box(mesh, (pit.width + 5.0, 4.6, .56), (pit.x, y, 1.27), .15, EDGE)
            floor = -PIT_DEPTH
            for step in range(6):
                # Successive stone courses extend farther into the pit as they descend.
                width = 1.92 + step * .84
                top = .27 - step * .92
                height = top - floor
                inset = .82 + width / 2
                span = pit.width - 2 * (.82 + width)
                bevel_box(mesh, (width, pit.depth - 1.56, height),
                          (x - side * inset, pit.y, floor + height / 2), .12, STONE)
                bevel_box(mesh, (span, width, height),
                          (pit.x, y - side * inset, floor + height / 2), .12, STONE)
                # Projecting slate nosings give a visible riser shadow at middle distance.
                lip = width + .84
                mesh.box((.22, pit.depth - 1.65, .14),
                         T(x - side * lip, pit.y, top - .13), mat_id=SLAB)
                mesh.box((span - .14, .22, .14),
                         T(pit.x, y - side * lip, top - .13), mat_id=SLAB)
            for offset in np.arange(-pit.width / 2 + 5.0, pit.width / 2, 8.0):
                bevel_box(mesh, (2.3, 1.3, 2.20), (pit.x + offset, y, 1.04), .13, STONE)
            _signal_gallery(mesh, index, side, x0, x1, y)
            for end in (-1, 1):
                _banner_post(mesh, x, pit.y + end * pit.depth * .32, index + end + side)


def _signal_gallery(mesh, index, side, left, right, y):
    """Open timber bays and braced signal platforms along the court's stone parapets."""
    axis_y = y + side * .77
    for bay, x in enumerate(np.arange(left + 12, right - 8, 25.1)):
        if abs(x) < 12 or (abs(x) < 25 and bay % 2 == 0):
            continue
        span = 6.1 + .8 * ((bay + index) % 3)
        height = 5.3 + .72 * ((bay + index) % 3)
        top = 1.3 + height
        for dx in (-span/2, span/2):
            bx = x + dx
            bevel_box(mesh, (1.19, 1.16, .78), (bx, axis_y, 1.72), .16, EDGE)
            bevel_box(mesh, (.45, .45, height), (bx, axis_y, 1.3+height/2), .06, WOOD)
            _beam(mesh, (bx, axis_y, 2.18), (bx, axis_y+side*1.45, 1.2), .24, .26, WOOD)
        for z in (top - .18, top - 2.02):
            bevel_box(mesh, (span + .8, .44, .34), (x, axis_y, z), .07, WOOD)
        _beam(mesh, (x-span/2, axis_y, 2.08), (x+span/2, axis_y, top-2.14), .22, .26, WOOD)
        _beam(mesh, (x+span/2, axis_y, 2.08), (x-span/2, axis_y, top-2.14), .22, .26, WOOD)
        if (bay + index) % 2 == 0:
            cloth(mesh, 2.6, 2.92, (x - 1.3, axis_y, top - .47),
                  FABRIC, sag=.32, columns=9, rows=8, phase=.82 * (bay + index), vertical=False)


def _banner_post(mesh, x, y, variant):
    height = 8.2 + (variant % 3) * .68
    bevel_box(mesh, (1.35, 1.32, .73), (x, y, 1.61), .16, SLAB)
    mesh.tube((x, y, 1.63), (x, y, height), .183, WOOD, seg=9)
    mesh.tube((x-1.58, y, height-.29), (x+1.58, y, height-.29), .084, BRONZE, seg=7)
    cloth(mesh, 2.86, 4.41, (x-1.43, y, height-.31),
          FABRIC, sag=.64, columns=10, rows=11, phase=.40 * variant, vertical=False)


def _beam(mesh, start, stop, width, thickness, material):
    from .geometry import frame_from_axis
    transform = frame_from_axis(start, stop)
    transform = transform @ R("x", pi / 2)
    mesh.box((width, np.linalg.norm(np.subtract(stop, start)), thickness), transform, mat_id=material)


def _bridges(mesh):
    half = CAUSEWAY_WIDTH / 2
    ys = (32, 66, 428, 462)
    for a, b in zip(ys, ys[1:]):
        za, zb = float(deck_height(a)), float(deck_height(b))
        _beam(mesh, (0, a, za - 0.38), (0, b, zb - 0.38), CAUSEWAY_WIDTH, 0.76, WOOD)
    # Keep both decks level and leave the four entries to each crossing open to traffic.
    crossing_edges = [edge for y in CROSS_BUSES for edge in (y - 6.6, y + 6.6)]
    rail_spans = ((ys[0], ys[1]), *zip([ys[1], *crossing_edges[1::2]],
                                     [*crossing_edges[::2], ys[2]]), (ys[2], ys[3]))
    for a, b in rail_spans:
        za, zb = float(deck_height(a)), float(deck_height(b))
        for side in (-1, 1):
            _beam(mesh, (side * (half - .31), a, za + 0.74), (side * (half - .31), b, zb + .74), .22, .27, BRONZE)
    for y in np.arange(35, 460, 2.45):
        z = float(deck_height(y))
        if all(abs(y - crossing) > 6.6 for crossing in CROSS_BUSES):
            for side in (-1, 1):
                x = side * (half - .31)
                mesh.box((0.20, 0.20, 0.89), T(x, y, z + 0.38), mat_id=WOOD)
        mesh.box((CAUSEWAY_WIDTH, 0.065, .035), T(0, y, z + 0.024), mat_id=SLAB)
    for y in np.arange(72, 429, 22):
        for x in (-4.8, 4.8):
            rings(mesh, [section(x, y, z, w, d, .15) for z, w, d in
                         ((-PIT_DEPTH, 3.5, 3.0), (-4, 3.4, 2.9), (CAUSEWAY_DECK - .78, 1.75, 1.65))], STONE)
            for sign in (-1, 1):
                outer = np.sign(x) * 6.17
                _beam(mesh, (x, y, 2.75), (outer, y + 7.7 * sign, 7.52), .51, .58, WOOD)
                _beam(mesh, (x, y, 5.0), (outer, y + 4.0 * sign, 7.52), .28, .33, WOOD)
    for side in (-1, 1):
        x = side * 6.85
        for y in np.arange(79, 425, 9.25):
            if any(abs(y - crossing) < 11.1 for crossing in CROSS_BUSES):
                continue
            bevel_box(mesh, (.56, 8.9, .64), (x, y, CAUSEWAY_DECK + .27), .08, STONE)
            for offset in (-2.9, 0., 2.9):
                bevel_box(mesh, (.63, 1.18, .47), (x, y + offset, CAUSEWAY_DECK + .76), .08, EDGE)
    for y in CROSS_BUSES:
        bevel_box(mesh, (670, 12.6, 0.85), (0, y, CAUSEWAY_DECK - .425), .18, WOOD)
        for side in (-1, 1):
            for a, b in ((-335, -half - .35), (half + .35, 335)):
                mesh.box((b - a, .21, .24), T((a + b) / 2, y + side * 6.05, CAUSEWAY_DECK + .75), mat_id=BRONZE)
            for x in np.arange(-332, 333, 4.4):
                if abs(x) > half + .35:
                    mesh.box((.21, .21, .92), T(x, y + side * 6.05, CAUSEWAY_DECK + .39), mat_id=WOOD)
        for x in np.arange(-320, 325, 20):
            bevel_box(mesh, (2.1, 3.1, CAUSEWAY_DECK), (x, y, CAUSEWAY_DECK / 2), .22, STONE)
            for side in (-1, 1):
                for step in (-1, 1):
                    _beam(mesh, (x, y + 1.18 * side, 2.9), (x + step * 6.8, y + 5.43 * side, 7.51),
                          .46, .49, WOOD)
                if abs(x) < 15 or int(x / 20) % 2:
                    continue
                rim = y + side * 6.16
                bevel_box(mesh, (12.4, .67, .69), (x, rim, CAUSEWAY_DECK + .34), .10, STONE)
                for offset in (-4., 0., 4.):
                    bevel_box(mesh, (1.85, .74, .56), (x + offset, rim, CAUSEWAY_DECK + .91), .08, EDGE)
                mount = y + side * 6.42
                _beam(mesh, (x - 2.68, mount, 7.62), (x + 2.68, mount, 7.62), .13, .18, BRONZE)
                cloth(mesh, 4.94, 4.38, (x - 2.47, mount, 7.52), FABRIC, sag=.38,
                      columns=8, rows=11, vertical=False)


def _cpu_pyramid(mesh):
    cx, cy = PYRAMID_CENTER
    for row in range(PYRAMID_ROWS):
        radius = PYRAMID_HALF - row * PYRAMID_TREAD
        low, top = row * PYRAMID_RISE, (row + 1) * PYRAMID_RISE
        rings(mesh, [section(cx, cy, z, 2 * radius - trim, 2 * radius - trim, 1.18) for z, trim in (
            (low - .08, 0), (top - .26, .23), (top, .36)
        )], TREAD)
        rings(mesh, [section(cx, cy, z, 2 * radius - .07, 2 * radius - .07, 1.18)
                     for z in (top - .19, top - .071)], EDGE if row % 6 == 0 else SLAB)
        offset = T(cx, cy, 0)
        for side in range(4):
            transform = offset @ R("z", side * pi / 2)
            center = (0, -radius + PYRAMID_TREAD / 2, top + .085)
            bevel_box(mesh, (10.5, PYRAMID_TREAD + .36, .23), center, .12, SLAB, transform)
            for edge in (-radius + 1.6, radius - 1.6, -7.2, 7.2, -41, 41):
                if abs(edge) >= radius - 1:
                    continue
                bevel_box(mesh, (1.08, PYRAMID_TREAD + .22, .58), (edge, center[1], top + .26), .14, EDGE, transform)
            if row % 5 == 1:
                for v in np.arange(-radius + 3.6, radius - 2.0, 4.2):
                    mesh.box((.64, .068, .42), transform @ T(v, -radius - .014, low + .85), mat_id=EDGE)
            if row in (6, 17, 28):
                for sign in (-1, 1):
                    inner, outer = 7.6, radius - 1.5
                    bevel_box(mesh, (outer - inner, .71, .63),
                              (sign * (outer + inner) / 2, -radius - .18, top + .05), .14, STONE, transform)
                    for v in np.arange(inner + 1.1, outer - .44, 4.6):
                        bevel_box(mesh, (2.15, .91, .72), (sign * v, -radius - .24, top + .64), .14, EDGE, transform)
    for side in range(4):
        transform = T(cx, cy, 0) @ R("z", side * pi / 2)
        def world(x, y, z):
            return (transform @ (x, y, z, 1.))[:3]
        for offset, width in ((-4.45, 2.10), (4.45, 2.10), (-39, 1.52), (39, 1.52), (-75, 1.42), (75, 1.42)):
            rows = min(PYRAMID_ROWS, int((PYRAMID_HALF - abs(offset) - 1.6) / PYRAMID_TREAD))
            start = world(offset, -PYRAMID_HALF - 1.30, -.12)
            end = world(offset, -PYRAMID_HALF + rows * PYRAMID_TREAD - .63, rows * PYRAMID_RISE + .42)
            _beam(mesh, start, end, width, 2.26 if width > 2 else 1.80, STONE)
            for row in range(2, rows, 5):
                y = -PYRAMID_HALF + row * PYRAMID_TREAD
                z = row * PYRAMID_RISE + .66
                bevel_box(mesh, (width + .23, 1.41, .51), (offset, y, z), .12, EDGE, transform)
    top = PYRAMID_TOP
    w = 2 * PYRAMID_INNER_HALF + 1.7
    bevel_box(mesh, (w, w, .78), (cx, cy, top + .21), .18, SLAB)
    for side in range(4):
        transform = T(cx, cy, top) @ R("z", side * pi / 2)
        bevel_box(mesh, (w - 1.1, 1.60, 1.45), (0, -w/2 + .8, 1.03), .20, STONE, transform)
        for x in np.arange(-w/2 + 2, w/2 - 1, 4.2):
            bevel_box(mesh, (2.60, 1.66, 1.09), (x, -w/2 + .8, 2.0), .15, STONE, transform)
    imports = [("han_wonder.dae", (cx, cy + 9, top + .55), 21.8, 0, 1),
               ("han_wall_gate.dae", (cx, cy - PYRAMID_HALF - 4, .03), 12.8, 0, 0)]
    cauldrons = tuple((cx + x, cy + y, top + .58) for x, y in
                      ((-27,-26), (27,-26), (-27,25), (27,25), (-13,-26), (13,-26)))
    imports.extend(("han_temple_cauldron.dae", point, 2.75, 0, 2) for point in cauldrons)
    return imports, tuple((x, y, z + 2.51) for x, y, z in cauldrons)


def build_pyramid():
    mesh = MeshBuilder()
    _display(mesh)
    _arena(mesh)
    _bridges(mesh)
    imports, fire = _cpu_pyramid(mesh)
    imports.extend(_tower_bases(mesh))
    return Precinct(mesh, fire, tuple(imports))


def imported_structure(filename, height, material):
    source = read_dae(DAE_DIRECTORY / filename)[0]
    lo, hi = source.points.min(axis=0), source.points.max(axis=0)
    scale = height / (hi[2] - lo[2])
    transform = np.diag((scale, scale, scale, 1.0))
    transform[:3, 3] = -scale * np.array(((lo[0]+hi[0])/2, (lo[1]+hi[1])/2, lo[2]))
    return source.transformed(transform).to_blender(filename.removesuffix(".dae"), material)


def build_great_wall(crest):
    """A monumental crenellated Great Wall and fourteen fortress watch beacons on the eroded ridgeline."""
    mesh = MeshBuilder()
    direction = np.gradient(crest[:, :2], axis=0)
    tangent = direction / np.linalg.norm(direction, axis=1, keepdims=True)
    across = np.column_stack((-tangent[:, 1], tangent[:, 0], np.zeros(len(crest))))
    wall_bottom = crest - (0, 0, 48.0)
    wall_top = crest + (0, 0, 34.0)
    corners = np.stack((wall_bottom + across * 18.0, wall_bottom - across * 18.0,
                        wall_top - across * 12.0, wall_top + across * 12.0), axis=1)
    faces = [(0, 1, 2, 3)]
    for i in range(len(crest) - 1):
        for j in range(4):
            a, b = 4 * i + j, 4 * i + (j + 1) % 4
            faces.append((a, a + 4, b + 4, b))
    faces.append(tuple(range(len(crest) * 4 - 1, len(crest) * 4 - 5, -1)))
    mesh.add(corners.reshape(-1, 3), faces, STONE)
    for i, top in enumerate(wall_top):
        yaw = np.arctan2(tangent[i, 1], tangent[i, 0])
        step = np.linalg.norm(direction[i])
        frame = T(*top) @ R("z", yaw)
        for x, size in ((-.24 * step, 9.2), (.24 * step, 8.4)):
            for side in (-1, 1):
                bevel_box(mesh, (min(.38 * step, 14.5), 4.8, size),
                          (x, side * 9.8, size / 2), .55, EDGE, frame)

    watch = MeshBuilder()
    rings(watch, [section(0, 0, z, w, w, c) for z, w, c in
                  ((-34, 82, 5.5), (10, 86, 6.0), (68, 66, 3.8), (84, 76, 5.5))], STONE)
    for sign in (-1, 1):
        bevel_box(watch, (72, 6.2, 6.8), (0, sign * 34.5, 86.5), .85, EDGE)
        bevel_box(watch, (6.2, 72, 6.8), (sign * 34.5, 0, 86.5), .85, EDGE)
        for offset in (-26.5, 0, 26.5):
            bevel_box(watch, (13.5, 8.0, 11.5), (offset, sign * 34.5, 93.2), 1.1, STONE)
            bevel_box(watch, (8.0, 13.5, 11.5), (sign * 34.5, offset, 93.2), 1.1, STONE)
    bevel_box(watch, (22., 22., 7.4), (0, 0, 87.2), 2.0, SLAB)
    watch.cylinder(9.5, 5.0, T(0, 0, 92.8), BRONZE, seg=12)
    for z in (34.0, 52.0):
        bevel_box(watch, (24.0, 1.3, 8.2), (0, -37.2, z), .45, WOOD)

    placements = []
    for low, high in zip(np.linspace(4, len(crest) - 5, 15, dtype=int)[:-1],
                         np.linspace(4, len(crest) - 5, 15, dtype=int)[1:]):
        i = low + int(np.argmax(crest[low:high, 2]))
        x, y, z = crest[i]
        yaw = float(np.arctan2(tangent[i, 1], tangent[i, 0]))
        placements.append(((float(x), float(y), float(z)), yaw))
    return mesh, watch, placements


@dataclass(frozen=True)
class BasinRelief:
    modules: dict
    placements: tuple
    imports: tuple
    torches: tuple
    clearances: tuple


def _rampart(width, depth, height):
    mesh = MeshBuilder()
    for side in range(4):
        w, reach = (width, depth / 2) if side % 2 == 0 else (depth, width / 2)
        transform = R("z", side * pi / 2)
        gate = 9.0 if side in (0, 2) else 0.0
        spans = [(-w / 2, -gate), (gate, w / 2)] if gate else [(-w / 2, w / 2)]
        for left, right in spans:
            mid = (left + right) / 2
            # The retaining batter catches sun separately from the crenellated crown.
            rings(mesh, np.asarray([
                section(mid, -reach, z, right-left+inset, thick, .57)
                for z, inset, thick in ((-.35, 1.8, 6.4), (.83, 1.4, 6.0),
                                        (height - 1.0, .2, 3.3), (height, 0, 3.0))
            ]) @ transform[:3, :3].T, STONE)
            bevel_box(mesh, (right-left+.12, 3.88, .78), (mid, -reach, height - .23),
                      .27, SLAB, transform)
            for x in np.arange(left + 3.0, right - .8, 7.2):
                bevel_box(mesh, (4.0, 2.5, 1.32), (x, -reach-.36, height + .54), .18, EDGE, transform)
            for x in np.arange(left + 10, right - 6, 21):
                bevel_box(mesh, (4.8, 3.8, height - .8), (x, -reach-2.35, (height - .8)/2),
                          .42, STONE, transform)
    for x in (-width/2, width/2):
        for y in (-depth/2, depth/2):
            rings(mesh, [section(x, y, z, span, span, .65) for z, span in
                         ((-.21, 13), (.82, 12.7), (height+1.36, 9), (height+2.0, 9.5))], STONE)
    return mesh


def _outer_causeway(length=232.0):
    mesh = MeshBuilder()
    for a, b in ((-length/2, -length/2 + 7), (length/2 - 7, length/2)):
        bevel_box(mesh, (16.6, b-a, 2.9), (0, (a+b)/2, 1.27), .30, STONE)
    bevel_box(mesh, (16.6, length, 1.71), (0, 0, 2.45), .27, SLAB)
    for side in (-1, 1):
        x = side * 7.92
        bevel_box(mesh, (.88, length, .83), (x, 0, 3.64), .14, EDGE)
        for y in np.arange(-length/2 + 12, length/2, 16.8):
            bevel_box(mesh, (2.85, 4.6, 3.36), (x, y, 1.55), .35, STONE)
    return mesh


def _outer_pylon(height, width):
    mesh = MeshBuilder()
    rings(mesh, [section(0, 0, z, width * ratio, width * ratio * .90, .9)
                 for z, ratio in ((-.4, 1.13), (2.0, 1.10), (3.3, 1.0), (height - 1.5, .53),
                                  (height - .47, .58), (height, .58))], STONE)
    bevel_box(mesh, (width*.61, width*.56, .56), (0, 0, height - .16), .19, EDGE)
    return mesh


def build_basin_relief(seed=43124):
    """Modular stone districts ring the core, keeping the Display foreground clear."""
    rng = np.random.default_rng(seed)
    sizes = ((132, 105, 8.1), (178, 121, 10.2), (216, 147, 11.9))
    causeway_length = 232.0
    modules = {f"Rampart {i + 1}": _rampart(*size) for i, size in enumerate(sizes)}
    modules["Stone causeway"] = _outer_causeway(causeway_length)
    specs = ((24.0, 16.5), (38.0, 22.4), (54.0, 28.1))
    modules.update({f"Signal pylon {i+1}": _outer_pylon(*spec) for i, spec in enumerate(specs)})
    placements, imports, torches, clearances = [], [], [], []
    rows = (-980, -581, -154, 283, 687, 1075, 1460)
    columns = (-1460, -1165, -834, -477, 461, 786, 1116, 1450)
    for row, y in enumerate(rows):
        for col, x in enumerate(columns):
            if (row * 5 + col * 3) % 7 in (1, 3):
                continue
            offset = rng.uniform(-31., 31., 2)
            cx, cy = x + offset[0], y + offset[1]
            variant = (row + 2 * col) % 3
            yaw = pi / 2 if (row + col) % 5 == 0 else 0.0
            placements.append((f"Rampart {variant + 1}", (cx, cy, 0), yaw))
            hw, hd = np.array(sizes[variant][:2]) / 2
            if yaw:
                hw, hd = hd, hw
            for s in (-1, 1):
                ex, ey = cx + s * hw, cy + s * hd
                clearances.extend(((ex - 10, ex + 10, cy - hd - 10, cy + hd + 10),
                                   (cx - hw - 10, cx + hw + 10, ey - 10, ey + 10)))
            if (row + 2 * col) % 3 == 0:
                gate_y = cy - sizes[variant][1] / 2
                gate_x = cx if yaw == 0 else cx + sizes[variant][1] / 2
                imports.append(("han_wall_gate.dae", (gate_x, gate_y if yaw == 0 else cy, 0),
                                15.0, yaw, 0))
    towers_x = (-1393, -708, 653, 1342)
    for row, y in enumerate((-555, -214, 224, 601, 969, 1370)):
        for col, x in enumerate(towers_x):
            tx = x + rng.uniform(-82, 82)
            ty = y + rng.uniform(-66, 66)
            variant = (row + col*2) % 3
            # Several towers rise directly from the courts, the others sit on signal pylons.
            on_pylon = (row + col) % 5 != 2
            if on_pylon:
                placements.append((f"Signal pylon {variant+1}", (tx, ty, 0), 0))
            cap = specs[variant][0] - .32 if on_pylon else 0
            imports.append(("han_great_tower.dae", (tx, ty, cap), (25.0, 31.0, 37.0)[variant],
                            (row % 4) * pi / 2, 0))
            clearances.append((tx - 22, tx + 22, ty - 22, ty + 22))
    for y in (-364, 537, 878, 1244):
        for station in np.arange(-1508, 1510, causeway_length):
            if y == 537 and abs(station) < 440:
                continue
            placements.append(("Stone causeway", (station, y, 0), pi/2))
            clearances.append((station - causeway_length / 2, station + causeway_length / 2, y - 11, y + 11))
            torches.extend((station + offset, y + side * 7.35, 3.31)
                           for offset in (-66, 49) for side in (-1, 1))
    for x in (-992, -535, 548, 1015):
        for station in np.arange(-1336, 1480, causeway_length):
            placements.append(("Stone causeway", (x, station, 0), 0))
            clearances.append((x - 11, x + 11, station - causeway_length / 2, station + causeway_length / 2))
            torches.extend((x + side * 7.35, station + offset, 3.31)
                           for offset in (-47, 34) for side in (-1, 1))
    return BasinRelief(modules, tuple(placements), tuple(imports), tuple(torches), tuple(clearances))


def _die_profile(mesh, levels, cap):
    """A unit stone section with a separately shaded walking surface."""
    sections = [section(0, 0, z, width, depth) for z, width, depth in levels]
    faces = [(3, 2, 1, 0)]
    for base in range(0, 4 * (len(sections) - 1), 4):
        for corner in range(4):
            edge = base + corner
            nxt = base + (corner + 1) % 4
            faces.append((edge, nxt, nxt + 4, edge + 4))
    mesh.add(np.vstack(sections), faces, 0)
    mesh.add(sections[-1], [(0, 1, 2, 3)], cap)


def build_die_modules():
    """Lean, unit-sized prototypes. Placement determines the span, height and facing."""
    profiles = {
        "Cache plinth": (((-.08, 1, 1), (.21, .99, .98), (.21, .91, .87),
                          (.89, .88, .84), (1, .82, .76)), 1),
        "ALU retaining wall": (((-.08, 1, 1), (.82, 1, .66), (.89, 1, .84),
                                (1, 1, .77)), 2),
        "ALU corner turret": (((-.05, 1, 1), (.79, .73, .73), (.89, .91, .91),
                               (1, .84, .84)), 2),
        "Bus viaduct": (((.52, 1, .87), (.66, 1, 1), (1, 1, 1)), 2),
        "Junction landing": (((-.06, 1, 1), (.85, .95, .95), (1, 1, 1)), 2),
        "Signal pylon": (((-.032, 1, 1), (.14, .96, .96), (.86, .48, .48),
                          (1, .63, .63)), 2),
        "Signal beacon": (((-.032, 1, 1), (.14, .96, .96), (.86, .48, .48),
                           (.94, .63, .63)), 2),
    }
    meshes = {}
    for name, (levels, cap) in profiles.items():
        mesh = meshes[name] = MeshBuilder()
        _die_profile(mesh, levels, cap)
    for x in (-.30, .30):
        meshes["Bus viaduct"].box((.19, .72, .64), T(x, 0, .24))
    meshes["Signal beacon"].box((.28, .28, .065), T(0, 0, .9675), 3)
    return meshes
