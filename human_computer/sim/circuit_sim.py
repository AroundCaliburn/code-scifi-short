"""Clocked CPU and world-addressed RGBA atlas for every frame of the shot."""
import argparse
from dataclasses import dataclass
from functools import lru_cache
from math import cos, exp, pi, sin
from pathlib import Path
import tempfile

import numpy as np

if __package__:
    from .stage_layout import (ANCHORS, CAUSEWAY_WIDTH, CROSS_BUSES, DISPLAY_Y, FPS, FRAME_COUNT,
                               HERO_GATE, PITS, PYLONS, PYRAMID_CENTER, PYRAMID_HALF)
else:
    from stage_layout import (ANCHORS, CAUSEWAY_WIDTH, CROSS_BUSES, DISPLAY_Y, FPS, FRAME_COUNT,
                              HERO_GATE, PITS, PYLONS, PYRAMID_CENTER, PYRAMID_HALF)

CLOCK_PERIOD = 24
GRID = 256
CELL = 31.25
REGIMENT_FADE = (345.0, 615.0)
RANK_ORIGIN = (-247.7, -37.1)
RANK_SPACING = (2.05, 3.0)
ORIGIN = (-4015.625, -3790.625)
MACRO_SIZE = GRID * 2
MACRO_CELL = CELL / 2
ATLAS_SIZE = (MACRO_SIZE + 256, MACRO_SIZE)
# Preserve the stage tiles for the foreground and masonry. V6 has a separate full-size die.
VLSI_SIZE = 1024
VLSI_CELL = 9.0
VLSI_ORIGIN = (-4608.0, PYRAMID_CENTER[1] - 4608.0)
VLSI_RANK_SPACING = 1.6
VLSI_BUS_X, VLSI_BUS_Y, VLSI_JUNCTION = .85, .92, .99
VLSI_RELIEF_RADII = 165., 3800.
CPU_HISTORY = 20
EXECUTION_LANES = 12
EXECUTION_DELAYS = 48
WORD_BITS = 16
CACHE_ROWS = 8
COURT_TILE = (80, 48)
DETAIL_GRID = 128
DETAIL_ORIGIN = (-72.0, -51.0)
DETAIL_CELL = 0.82
PYRAMID_ATLAS_ORIGIN = (-151.0, 434.0)
PYRAMID_ATLAS_CELL = 2.36
# Absolute frame arrivals at the two input stations, repeated every four clocks.
HERO_A_EDGES = (6, 32, 53, 81)
HERO_B_EDGES = (11, 78)
HERO_GATE_DELAY = 6.0
FLIP_FRAMES = 2.8

EMPTY, CLOCK, ALU, REGISTER, MEMORY, IO, PLATFORM, BUS = range(8)


def _cpu_clearances():
    """Ground occupied by the permanent pyramid, open courts and elevated roads."""
    x, y = PYRAMID_CENTER
    half = PYRAMID_HALF + 22.
    yield x - half, x + half, y - half, y + half
    for pit in PITS:
        left, right, low, high = pit.bounds
        yield left - 8., right + 8., low - 8., high + 8.
    spine = CAUSEWAY_WIDTH / 2 + 3.
    yield -spine, spine, 29., 465.
    for y in CROSS_BUSES:
        yield -338., 338., y - 9., y + 9.


@dataclass(frozen=True)
class Messenger:
    x: float
    y: float
    phase: float
    strength: float
    direction: str
    chariot: bool = False
    leader: bool = True
    velocity: tuple[float, float] = (0., 0.)
    visibility: float = 1.


def ripple_add(a, b, width=8):
    """Return a fixed-width sum and every carry-out of the full-adder chain."""
    result = 0
    carry = 0
    outputs = []
    for bit in range(width):
        lhs, rhs = (a >> bit) & 1, (b >> bit) & 1
        propagate = lhs ^ rhs
        result |= (propagate ^ carry) << bit
        carry = (lhs & rhs) | (propagate & carry)
        outputs.append(carry)
    return result, outputs


def eased_flip(elapsed, duration=FLIP_FRAMES):
    phase = np.clip(elapsed / duration, 0.0, 1.0)
    return phase * phase * (3.0 - 2.0 * phase)


def hero_signals(frame):
    cycle = 4 * CLOCK_PERIOD

    def input_at(t, edges):
        return int(sum(edge <= t % cycle for edge in edges) % 2)

    def transition(edges):
        phase = (frame - 8) % cycle
        previous_edge = max((edge for edge in edges if edge <= phase), default=edges[-1] - cycle)
        before = input_at(previous_edge - 0.001, edges)
        after = 1 - before
        return before + (after - before) * float(eased_flip(phase - previous_edge))

    output_edges = []
    for edge in sorted((*HERO_A_EDGES, *HERO_B_EDGES)):
        before = input_at(edge - 0.001, HERO_A_EDGES) & input_at(edge - 0.001, HERO_B_EDGES)
        after = input_at(edge, HERO_A_EDGES) & input_at(edge, HERO_B_EDGES)
        if before != after:
            output_edges.append(edge + HERO_GATE_DELAY)
    return transition(HERO_A_EDGES), transition(HERO_B_EDGES), transition(output_edges)


def world_to_grid(x, y):
    return (
        np.clip(np.floor((np.asarray(x) - ORIGIN[0]) / CELL).astype(int), 0, GRID - 1),
        np.clip(np.floor((np.asarray(y) - ORIGIN[1]) / CELL).astype(int), 0, GRID - 1),
    )


def detail_to_grid(x, y):
    return (
        np.clip(np.floor((np.asarray(x) - DETAIL_ORIGIN[0]) / DETAIL_CELL).astype(int), 0, DETAIL_GRID - 1),
        np.clip(np.floor((np.asarray(y) - DETAIL_ORIGIN[1]) / DETAIL_CELL).astype(int), 0, DETAIL_GRID - 1),
    )


def garrison_positions():
    return tuple((*point, role) for role, point in enumerate(HERO_GATE))


def musical_drive(frame):
    """Courier torch emphasis at the editorial swell markers."""
    time = np.asarray(frame) / FPS
    swells = sum(strength * np.exp(-0.5 * ((time - at) / width) ** 2)
                 for at, width, strength in ((12, 1.2, .19), (24, 1.42, .26),
                                             (37, 1.25, .38), (43, 1.26, .34)))
    return 1.0 + swells


def wave_delay(x, y, *, jitter=False):
    """Broadcast clock travel times in frames, shared by the texture and the physical flags."""
    x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    north = y - PYRAMID_CENTER[1]
    radius = np.hypot(x, north)
    radial = radius * .064 + 4.1 * np.sin(.0043 * x + .0011 * north) + 2.1 * np.sin(north * .0065)
    court_delay = 19.7 + (y - 72) * .122 + np.abs(x) * .091 + 2.5 * np.sin(y * .024 + x * .012)
    court = (np.abs(x) < 307) & (y > 75) & (y < 420)
    terrace = (np.abs(x) <= PYRAMID_HALF + 2) & (np.abs(north) <= PYRAMID_HALF + 2)
    terrace_delay = np.maximum(np.abs(x), np.abs(north)) * .218 + .032 * x + 2.0 * np.sin(north * .045)
    display = (x > -68) & (x < -10.5) & (y > DISPLAY_Y[0]) & (y < DISPLAY_Y[1])
    display_delay = 9.5 + (y + 47) * .87 + (-12 - x) * .72 + 2.8 * np.sin(y * .11)
    delay = np.where(display, display_delay, np.where(terrace, terrace_delay,
                     np.where(court, court_delay, radial)))
    if jitter:
        fixed = np.sin(x * 12.9898 + y * 78.233) * 43758.5453
        delay += (fixed - np.floor(fixed) - .5) * 2.6
    return delay


def flag_states(frame, delay):
    """Crisp binary clock, eased only during the physical turnover."""
    cycle, elapsed = np.divmod(frame - delay, CLOCK_PERIOD)
    value = np.mod(cycle, 2)
    return (1 - value) + (2 * value - 1) * eased_flip(elapsed)


def _runs(mask):
    """Return half-open contiguous intervals in a boolean row."""
    return np.flatnonzero(np.diff(mask, prepend=False, append=False)).reshape(-1, 2)


def _tiles(mask, width, depth):
    """Return aligned rectangles whose entire footprint is available."""
    rows, columns = mask.shape
    ny, nx = rows // depth, columns // width
    tiles = mask[:ny * depth, :nx * width].reshape(ny, depth, nx, width)
    y, x = np.nonzero(tiles.all(axis=(1, 3)))
    return np.column_stack((x * width, y * depth, (x + 1) * width, (y + 1) * depth))


def _viaduct_spans(route, available):
    """Follow full-width lane bands, breaking the deck only where the atlas has a gap."""
    spans = []
    for top, bottom in _runs(route.sum(axis=1) >= 12):
        usable = (route[top:bottom] & available[top:bottom]).all(axis=0)
        for left, right in _runs(usable):
            if right - left < 2:
                continue
            # Limit span length while sharing exact joints between neighboring decks.
            cuts = np.linspace(left, right, (right - left + 4) // 5 + 1, dtype=np.int32)
            spans.extend((a, top, b, bottom) for a, b in zip(cuts[:-1], cuts[1:]))
    return np.asarray(spans, dtype=np.int32).reshape(-1, 4)


def _die_rectangles(rectangles):
    """Convert texel edge rectangles into center XY and footprint size in meters."""
    lo, hi = np.hsplit(np.asarray(rectangles).reshape(-1, 4), 2)
    return VLSI_ORIGIN + (lo + hi) * (.5 * VLSI_CELL), (hi - lo) * VLSI_CELL


class Circuit:
    """The atlas stores low-to-high world Y. PNG export flips to a north-up image."""

    def __init__(self):
        self.y, self.x = np.indices((GRID, GRID))
        self.kind = np.zeros((GRID, GRID), dtype=np.uint8)
        self.axis = np.zeros_like(self.kind)
        self._layout()
        self.instructions, self.cache = self._clock_cpu()
        self._execution_frame = None
        my, mx = np.indices((MACRO_SIZE, MACRO_SIZE))
        self.macro_delay = wave_delay(ORIGIN[0] + (mx + .5) * MACRO_CELL, ORIGIN[1] + (my + .5) * MACRO_CELL)
        self.bus_delay = (np.abs(mx - 256) + np.abs(my - 244)) * .26
        kinds = self.kind[my // 2, mx // 2]
        self.macro_bus = kinds == BUS
        self.macro_kinds = np.where(self.macro_bus, 0.90 + 0.03 * self.axis[my // 2, mx // 2], kinds / BUS)
        self.macro_presence = (kinds >= CLOCK) & (kinds <= IO)
        self.detail_roles = np.full((DETAIL_GRID, DETAIL_GRID), -1, dtype=np.int8)
        self.detail_presence = np.zeros((DETAIL_GRID, DETAIL_GRID), dtype=np.float32)
        for x, y, role in garrison_positions():
            i, j = detail_to_grid(x, y)
            self.detail_presence[j, i] = 1
            self.detail_roles[j, i] = role
        v, u = np.indices((DETAIL_GRID, DETAIL_GRID))
        self.display_delay = wave_delay(DETAIL_ORIGIN[0] + (u + .5) * DETAIL_CELL,
                                        DETAIL_ORIGIN[1] + (v + .5) * DETAIL_CELL)
        self.terrace_delay = wave_delay(PYRAMID_ATLAS_ORIGIN[0] + (u + .5) * PYRAMID_ATLAS_CELL,
                                        PYRAMID_ATLAS_ORIGIN[1] + (v + .5) * PYRAMID_ATLAS_CELL)
        self._build_floorplan()
        w, h = COURT_TILE
        cu, cv = np.meshgrid(np.arange(w), np.arange(h))
        self._court_pixels = np.stack([self._court_layout(i, cu, cv) for i in range(len(PITS))])

    def _build_floorplan(self):
        """Populate mirrored banks, gates and a connected crossbar before playback."""
        iy, ix = np.ogrid[:VLSI_SIZE, :VLSI_SIZE]
        center = VLSI_SIZE // 2
        # Integer mask arithmetic mirrors the east and west die halves around x=0.
        across = np.maximum(ix - center, center - ix - 1)
        x = VLSI_ORIGIN[0] + (ix + .5) * VLSI_CELL
        y = VLSI_ORIGIN[1] + (iy + .5) * VLSI_CELL
        district_y, row = np.divmod(iy - center + 12, 102)
        offset = 19 + 11 * ((district_y + 1) % 3)
        district_x, column = np.divmod(across + offset, 114)
        east_west = (row <= 3 + district_y % 2) & (across >= 2)
        north_south = (column <= 2 + (district_x + district_y) % 3) | (across < 2)
        junction = (row <= 5 + district_y % 2) & ((column <= 4 + (district_x + district_y) % 3) | (across < 3))
        reserve = (np.abs(x) < 81) & (y >= DISPLAY_Y[0] - 9) & (y <= DISPLAY_Y[1] + 9)
        for left, right, low, high in _cpu_clearances():
            reserve |= ((x > left) & (x < right) & (y > low) & (y < high))
        bus = (east_west | north_south | junction) & ~reserve
        active = ~bus & ~reserve

        # Split each supertile into cache, gate and register slices. Gate macros
        # pack 1x2, 2x2 or 4x2 groups on a smaller shared placement grid.
        section = (district_x + 2 * district_y + column // 29 + row // 34) % 5
        memory = section <= 1
        register = section == 2
        orient = (district_x + district_y) % 3 == 1
        u = np.where(orient, row, column)
        v = np.where(orient, column, row)
        lane = u % (7 + (district_x + district_y) % 3)
        word = v % (19 + section * 2)
        fanout = 1 << ((u // 14 + v // 10 + district_x) % 3)
        gate_pitch = fanout * 3 + 2
        stripe = np.where(memory, lane == 0, u % 12 == 0)
        alley = np.where(memory, stripe | (word == 0),
                         np.where(register, (u % 11 == 0) | (v % 15 == 0),
                                  (u % gate_pitch == 0) | (v % 8 == 0)))
        fabric = np.where(alley, .16, .98).astype(np.float32)
        # The inner parallel slots occupy part of a texel and reduce rank coverage locally.
        rank = np.where(alley, .84, 1.0)
        atlas = np.empty((VLSI_SIZE, VLSI_SIZE, 4), dtype=np.float32)
        atlas[..., 1] = np.where(active, fabric, 0)
        atlas[..., 2] = np.where(active, np.where(memory, .25, np.where(register, .44, .61)), 0)
        atlas[..., 2] = np.where(bus, np.where(junction, VLSI_JUNCTION,
                                               np.where(north_south, VLSI_BUS_Y, VLSI_BUS_X)), atlas[..., 2])
        atlas[..., 3] = np.where(active, rank, 0)
        self._floorplan = atlas
        self._bank_orientation = orient
        self._district_y = district_y[:, 0]

        # Keep the physical die mirrored. The instruction lanes and phase offsets
        # are decoded per bank and independently on each side of the central spine.
        bank = district_x * 11 + district_y * 7 + u // 14 * 3 + v // 16 + 9 * (ix >= center)
        kind = np.where(memory, 0, np.where(register, 1, 2))
        word_line = np.where(memory, u // 2, v // 3) % CACHE_ROWS
        bit = np.where(memory, v // 2, (u % gate_pitch) * 2 + v // 3) % WORD_BITS
        self._flag_index = self._execution_address(kind, bank % EXECUTION_LANES,
                                                  (bank * 7 + section * 11) % EXECUTION_DELAYS,
                                                  word_line, bit)
        self._flag_scratch = np.empty((VLSI_SIZE, VLSI_SIZE), dtype=np.float32)
        self._bus_pixels = np.flatnonzero(bus)
        self._packet_paths(atlas[..., 2], bus)

    @staticmethod
    def _execution_address(kind, lane, delay, row, bit):
        return ((((kind * EXECUTION_LANES + lane) * EXECUTION_DELAYS + delay)
                  * CACHE_ROWS + row) * WORD_BITS + bit).astype(np.int32)

    def _packet_paths(self, module, bus):
        """Build directed spine and L-shaped routes on the existing physical crossbar."""
        cells, times, lanes = [], [], []
        center = VLSI_SIZE // 2

        def add(x, y, travel, lane):
            x, y, travel = np.broadcast_arrays(x, y, travel)
            keep = bus[y, x]
            cells.append((y[keep] * VLSI_SIZE + x[keep]).astype(np.intp))
            times.append(travel[keep])
            lanes.append(np.full(keep.sum(), lane % EXECUTION_LANES, dtype=np.intp))

        y = np.arange(VLSI_SIZE)[:, None]
        add(np.array((center - 1, center))[None, :], y, np.abs(y - center) * .235, 0)
        edges = np.r_[0, np.flatnonzero(np.diff(self._district_y)) + 1, VLSI_SIZE]
        for i, (first, last) in enumerate(zip(edges[:-1], edges[1:])):
            if last - first < 25:
                continue
            cross = np.flatnonzero(np.count_nonzero(module[first:last] == np.float32(VLSI_BUS_X), axis=1) > VLSI_SIZE // 2)
            if not cross.size:
                continue
            y0 = int(first + cross[0])
            lanes_y = np.flatnonzero(np.count_nonzero(module[y0 + 9:last] == np.float32(VLSI_BUS_Y), axis=0) >
                                     (last - y0 - 9) * .68)
            for side in (-1, 1):
                side_lanes = lanes_y[(lanes_y - center) * side > 80]
                if not side_lanes.size:
                    continue
                trunks = _runs(np.isin(np.arange(VLSI_SIZE), side_lanes))
                for branch in range(2):
                    low, high = trunks[(i * 3 + (side > 0) + branch * 2) % len(trunks)]
                    x0 = (low + high - 1) // 2
                    rows = np.arange(y0 + branch, y0 + branch + 2)[:, None]
                    x = np.arange(center, x0 + side, side)[None, :]
                    wait = abs(y0 - center) * .235 + branch * 5 + (side > 0) * 3
                    lane = i * 5 + (side > 0) * 3 + branch
                    add(x, rows, wait + abs(x - center) * .26, lane)
                    y = np.arange(y0 + 1, last)[:, None]
                    x = np.arange(low, high)[None, :]
                    add(x, y, wait + abs(x - center) * .26 + (y - y0) * .26, lane)
        self._route_cells = np.concatenate(cells)
        self._route_times = np.concatenate(times)
        self._route_lanes = np.concatenate(lanes)

    def _court_layout(self, court, u, v):
        macro = (u // 20) + 4 * (v // 16)
        kind = (court + macro // 3) % 3
        lane = (court * 5 + macro) % EXECUTION_LANES
        return self._execution_address(kind, lane, (court * 7 + macro * 3) % EXECUTION_DELAYS,
                                       (v // 2) % CACHE_ROWS, (u // 2 + 3 * (v // 12)) % WORD_BITS)

    def court_addresses(self, positions):
        """Addresses for physical stations, sampled from the same texels as the court shader."""
        x, y = np.asarray(positions)[:, :2].T
        i = np.clip(np.rint(x / 219).astype(int) + 1, 0, 2)
        j = np.clip(np.rint((y - 126.5) / 122).astype(int), 0, 2)
        w, h = COURT_TILE
        u = np.clip(np.floor((x - (i - 1) * 219 + 86) * w / 172).astype(int), 0, w - 1)
        v = np.clip(np.floor((y - (126.5 + 122 * j) + 46) * h / 92).astype(int), 0, h - 1)
        return self._court_pixels[3 * j + i, v, u]

    def court_states(self, frame, addresses):
        base = int(np.floor(frame))
        current = self._execution_lookup(base)[addresses]
        fraction = frame - base
        if fraction:
            current += (self._execution_lookup(base + 1)[addresses] - current) * eased_flip(fraction, 1.)
        return current

    def relief_placements(self, exclusions=()):
        """Static atlas-aligned XYZ scales and headings for the V8 architecture.

        Rows are (world X, world Y, width, depth, height, heading radians).
        Exclusions are occupied world-space bounds (x min, x max, y min, y max).
        """
        atlas = self._floorplan
        module = atlas[..., 2]
        x, y = (np.arange(VLSI_SIZE, dtype=np.float32) + .5) * VLSI_CELL + np.asarray(VLSI_ORIGIN)[:, None]
        radius = np.hypot(x[None, :], y[:, None] - PYRAMID_CENTER[1])
        margin = VLSI_CELL / np.sqrt(2)
        inner, outer = VLSI_RELIEF_RADII
        available = (radius >= inner + margin) & (radius <= outer - margin)
        towers = ((x - .27 * h, x + .27 * h, y - .24 * h, y + .24 * h) for x, y, h in PYLONS)
        for left, right, top, bottom in (*_cpu_clearances(), *towers, *exclusions, (-110, 25, -170, 78)):
            i0, j0 = np.floor((np.array((left, top)) - VLSI_ORIGIN) / VLSI_CELL).astype(int)
            i1, j1 = np.ceil((np.array((right, bottom)) - VLSI_ORIGIN) / VLSI_CELL).astype(int)
            i0, j0, i1, j1 = np.clip((i0, j0, i1, j1), 0, VLSI_SIZE)
            available[j0:j1, i0:i1] = False

        rng = np.random.default_rng(8170)
        parts = {}

        def add(name, xy, size, height, heading=0.):
            values = np.column_stack((xy, np.broadcast_to(size, (len(xy), 2)),
                                      np.broadcast_to(height, len(xy)), np.broadcast_to(heading, len(xy))))
            parts.setdefault(name, []).append(values)

        occupied = available & (atlas[..., 3] > 0)
        # Keep cache plinth edges inside their own atlas bays, with an aisle at every ledge.
        banks = occupied & (module < .5) & (atlas[..., 1] > .5)
        for rotated in (False, True):
            candidates = banks & (self._bank_orientation == rotated)
            rects = _tiles(candidates.T if rotated else candidates, 2, 3)
            if rotated:
                rects = rects[:, (1, 0, 3, 2)]
            xy, size = _die_rectangles(rects)
            add("Cache plinth", xy, size - (2.2, 2.2), rng.uniform(2.0, 4.5, len(xy)))

        # Four retaining walls enclose each logic yard. Opposite corner turrets break up the profile.
        xy, size = _die_rectangles(_tiles(occupied & (module == np.float32(.61)), 6, 5))
        court = size - 5.6
        height = rng.uniform(3.0, 4.55, len(xy))
        for axis in (0, 1):
            for side in (-1, 1):
                center = xy.copy()
                center[:, axis] += side * court[:, axis] * .5
                span = court[:, 1 - axis] + (2.2 if axis == 1 else -2.2)
                dimensions = np.column_stack((span, np.full(len(xy), 2.2)))
                add("ALU retaining wall", center, dimensions, height, (1 - axis) * np.pi / 2)
        for side in (-1, 1):
            center = xy + side * court * .5
            add("ALU corner turret", center, (4.2, 4.2), height + 1.45)

        road_height = 3.25
        horizontal = module == np.float32(VLSI_BUS_X)
        xy, size = _die_rectangles(_viaduct_spans(horizontal, available))
        add("Bus viaduct", xy, size - (0, 1.0), road_height)
        vertical = module == np.float32(VLSI_BUS_Y)
        junction = module == np.float32(VLSI_JUNCTION)
        edges = np.r_[0, np.flatnonzero(np.diff(self._district_y)) + 1, VLSI_SIZE]
        for first, last in zip(edges[:-1], edges[1:]):
            rects = _viaduct_spans(vertical[first:last].T, available[first:last].T)
            rects[:, (0, 2)] += first
            xy, size = _die_rectangles(rects[:, (1, 0, 3, 2)])
            add("Bus viaduct", xy, size[:, ::-1] - (0, 1.0), road_height, np.pi / 2)
            junction_row = junction[first:last]
            for low, high in _runs(junction_row.sum(axis=1) >= 12):
                crossings = (junction_row[low:high] & available[first + low:first + high]).all(axis=0)
                xy, size = _die_rectangles([(a, first + low, b, first + high)
                                            for a, b in _runs(crossings) if b - a >= 3])
                add("Junction landing", xy, size - .8, road_height)
                for index, edge in enumerate(((-1, -1), (-1, 0), (-1, 1), (1, -1), (1, 0), (1, 1))):
                    center = xy + (size * .5 - 4.5) * edge
                    beacon = (np.arange(len(xy)) + index + first) % 6 == 0
                    height = rng.uniform(12, 28, len(xy))
                    add("Signal pylon", center[~beacon], (6.0, 6.0), height[~beacon])
                    add("Signal beacon", center[beacon], (6.0, 6.0), height[beacon])

        return {name: np.ascontiguousarray(np.concatenate(values), dtype=np.float32)
                for name, values in parts.items()}

    def update_floorplan(self, frame):
        """Borrow the contiguous chip atlas, valid until the next update."""
        if not 0 <= frame < FRAME_COUNT:
            raise ValueError(f"frame must be in [0, {FRAME_COUNT - 1}]")
        np.take(self._execution_lookup(frame), self._flag_index, out=self._flag_scratch, mode="clip")
        self._floorplan[..., 0] = self._flag_scratch
        # A start bit followed by the serialized result word. The time-of-flight
        # coordinate is continuous across each right-angle junction.
        tick, age = np.divmod(frame - self._route_times, CLOCK_PERIOD)
        word = self.instructions[tick.astype(int) + CPU_HISTORY, self._route_lanes, 5]
        bit = (word >> np.clip((age * 1.8 - 2).astype(int), 0, WORD_BITS - 1)) & 1
        packet = np.where(age < 1.1, 1., np.where(age < 10, .29 + .67 * bit, .07))
        channel = self._floorplan.reshape(-1, 4)[:, 1]
        channel[self._bus_pixels] = .07
        np.maximum.at(channel, self._route_cells, packet)
        return self._floorplan

    def signal_map(self, frame):
        """Return an independent 1024x1024 floorplan snapshot for export or inspection."""
        return self.update_floorplan(frame).copy()

    def _block(self, x0, x1, y0, y1, kind, bank_width, row_pitch):
        x, y = self.x - x0, self.y - y0
        region = (x >= 0) & (self.x < x1) & (y >= 0) & (self.y < y1)
        self.kind[region & (x % bank_width != bank_width - 1) & (y % row_pitch != row_pitch - 1)] = kind

    def _line(self, x0, y0, x1, y1):
        if x0 == x1:
            self.kind[min(y0, y1):max(y0, y1) + 1, x0] = BUS
            self.axis[min(y0, y1):max(y0, y1) + 1, x0] |= 2
        else:
            self.kind[y0, min(x0, x1):max(x0, x1) + 1] = BUS
            self.axis[y0, min(x0, x1):max(x0, x1) + 1] |= 1

    def _sector(self, box, kind, lanes):
        x0, x1, y0, y1 = box
        self._block(x0 + 2, x1 - 1, y0 + 2, y1 - 1, kind, lanes, lanes + 3)
        self._line(x0, y0, x1, y0)
        self._line(x0, y1, x1, y1)
        self._line(x0, y0, x0, y1)
        self._line(x1, y0, x1, y1)
        middle = (x0 + x1) // 2
        self._line(middle, y0, middle, y1)
        if y1 - y0 > 18:
            y_center = (y0 + y1) // 2
            self._line(x0, y_center, x1, y_center)

    def _layout(self):
        sectors = (
            (13, 55, 25, 68, MEMORY, 7), (67, 108, 31, 68, REGISTER, 5),
            (143, 180, 22, 62, ALU, 7), (193, 232, 37, 67, IO, 5),
            (22, 69, 82, 113, MEMORY, 9), (80, 113, 82, 110, ALU, 6),
            (147, 179, 74, 109, MEMORY, 6), (188, 238, 81, 118, REGISTER, 7),
            (12, 44, 127, 166, REGISTER, 6), (55, 92, 131, 167, MEMORY, 8),
            (101, 117, 145, 175, IO, 5), (145, 173, 132, 168, ALU, 7),
            (184, 219, 132, 169, MEMORY, 9), (229, 246, 136, 172, IO, 6),
            (24, 62, 180, 226, MEMORY, 7), (73, 107, 187, 220, ALU, 6),
            (141, 170, 181, 216, REGISTER, 7), (180, 225, 183, 223, MEMORY, 8),
            (40, 91, 234, 250, IO, 7), (103, 156, 229, 248, MEMORY, 9),
            (170, 211, 236, 251, ALU, 7),
            # Interleaved reserve banks connect the command district to the outer sectors.
            (94, 117, 111, 128, REGISTER, 4), (96, 116, 132, 146, MEMORY, 5),
            (119, 139, 145, 167, ALU, 5), (138, 156, 116, 131, IO, 5),
            (156, 184, 109, 130, REGISTER, 7), (72, 96, 115, 127, ALU, 6),
            (70, 92, 170, 185, IO, 5), (93, 112, 172, 187, MEMORY, 5),
            (110, 126, 183, 222, REGISTER, 6), (41, 65, 69, 81, IO, 5),
        )
        for x0, x1, y0, y1, kind, lanes in sectors:
            self._sector((x0, x1, y0, y1), kind, lanes)

        for y, left, right in ((68, 34, 216), (110, 70, 230), (118, 42, 238),
                               (132, 45, 237), (169, 27, 232), (181, 40, 199),
                               (224, 25, 224), (237, 78, 210)):
            self._line(left, y, right, y)
        for x, bottom, top in ((34, 62, 85), (42, 109, 131), (70, 83, 134), (92, 161, 187),
                               (105, 64, 84), (117, 109, 187), (141, 107, 199), (169, 59, 182),
                               (184, 166, 203), (216, 65, 89), (230, 110, 155)):
            self._line(x, bottom, x, top)
        self._line(128, 15, 128, 251)
        self._line(57, 122, 204, 122)
        self._line(89, 130, 171, 130)
        self._line(94, 138, 157, 138)
        self._block(120, 128, 124, 133, ALU, 4, 5)
        self._block(129, 137, 124, 133, REGISTER, 4, 5)
        self._block(120, 128, 133, 144, MEMORY, 4, 6)
        self._block(129, 137, 133, 144, MEMORY, 4, 6)
        self._block(118, 120, 125, 138, REGISTER, 4, 7)
        self._block(118, 126, 139, 145, ALU, 4, 8)
        self._block(130, 139, 139, 145, REGISTER, 4, 8)
        self._block(123, 128, 120, 124, CLOCK, 6, 8)
        self._block(129, 134, 120, 124, CLOCK, 6, 8)
        self._line(121, 125, 121, 143)
        self._line(135, 125, 135, 143)
        self._line(128, 145, 147, 145)
        self._line(114, 141, 124, 141)
        self.kind[132:135, 127:130] = PLATFORM
        self.axis[132:135, 127:130] = 0
        # The main route forks around the masonry and rejoins past the north stair.
        for x in (126, 130):
            self._line(128, 131, x, 131)
            self._line(x, 131, x, 135)
            self._line(128, 135, x, 135)

        world_x = ORIGIN[0] + (self.x + .5) * CELL
        world_y = ORIGIN[1] + (self.y + .5) * CELL
        for index, pit in enumerate(PITS):
            x0, x1, y0, y1 = pit.bounds
            mask = (world_x >= x0) & (world_x <= x1) & (world_y >= y0) & (world_y <= y1)
            self.kind[mask] = (ALU, REGISTER, MEMORY)[index % 3]
            self.axis[mask] = 0
        for cross in CROSS_BUSES:
            ix0, iy = world_to_grid(-327, cross)
            ix1, _ = world_to_grid(327, cross)
            self._line(ix0, iy, ix1, iy)
        pyramid = (np.abs(world_x) < PYRAMID_HALF) & (np.abs(world_y - PYRAMID_CENTER[1]) < PYRAMID_HALF)
        self.kind[pyramid] = PLATFORM
        self.axis[pyramid] = 0
        route_column, y0 = world_to_grid(0, -4)
        _, y1 = world_to_grid(0, 450)
        self._line(route_column, y0, route_column, y1)

    @staticmethod
    def _clock_cpu():
        """Record the register operations of a fixed-point three-body kick/drift integrator."""
        scale = 4096
        mask = (1 << WORD_BITS) - 1
        position = np.array(((-3974, 996), (3974, -996), (0, 0)), dtype=int)
        velocity = np.array(((1911, 1772), (1911, 1772), (-3822, -3544)), dtype=int)
        memory = np.tile(np.r_[velocity.ravel(), position.ravel()][:, None], (1, CACHE_ROWS)) & mask
        trace, caches = [], []
        for tick in range(-CPU_HISTORY, FRAME_COUNT // CLOCK_PERIOD + 2):
            caches.append(memory.copy())
            offset = (position[None, :, :] - position[:, None, :]) / scale
            distance_squared = np.sum(offset**2, axis=-1) + .045**2
            acceleration = np.sum(offset / distance_squared[..., None]**1.5, axis=1)
            kick = np.rint(acceleration * (scale / 32)).astype(int)
            operations = []
            for group, registers in enumerate((velocity, position)):
                delta = kick if group == 0 else velocity >> 5  # Drift with the newly kicked velocities.
                for i, rhs in enumerate(delta.ravel()):
                    lane = group * 6 + i
                    lhs = int(registers.flat[i]) & mask
                    rhs = int(rhs) & mask
                    value, carry = ripple_add(lhs, rhs, WORD_BITS)
                    address = (tick * 3 + lane * 5) % CACHE_ROWS
                    carry_word = sum(bit << j for j, bit in enumerate(carry))
                    operations.append((lhs, rhs, lhs ^ rhs, lhs & rhs, carry_word, value, address))
                    registers.flat[i] = ((value + (1 << (WORD_BITS - 1))) & mask) - (1 << (WORD_BITS - 1))
                    memory[lane, address] = value
            trace.append(operations)
        return np.asarray(trace, dtype=np.int32), np.asarray(caches, dtype=np.int32)

    def _execution_lookup(self, frame):
        if self._execution_frame == frame:
            return self._execution_values
        tick, phase = np.divmod(frame - np.arange(EXECUTION_DELAYS), CLOCK_PERIOD)
        lane, row, bit = np.ogrid[:EXECUTION_LANES, :CACHE_ROWS, :WORD_BITS]
        tick = tick[None, :, None].astype(np.intp) + CPU_HISTORY
        phase = phase[None, :, None, None]
        lhs, rhs, propagate, generate, carry, result, address = np.moveaxis(self.instructions[tick, lane], -1, 0)
        lhs, rhs, propagate, generate, carry, result, address = (
            value[..., None] for value in (lhs, rhs, propagate, generate, carry, result, address)
        )
        row = row[:, None, :, :]
        latched = self.cache[tick, np.arange(EXECUTION_LANES)[:, None, None], row[..., 0]][..., None]
        selected = row == address
        memory = np.where(selected & (phase < 7), lhs, np.where(selected & (phase >= 19), result, latched))
        # The active word line is shown in full. Neighboring rows expose alternating
        # true/latched columns so the row decoder reads at wide-shot scale.
        memory = ((memory >> bit) & 1) * (selected | ((bit + row) % 4 < 3))
        registers = (np.where(phase < 7, rhs, np.where(phase < 18, lhs, result)) >> bit) & 1
        gates = np.where(row % 3 == 0, generate, propagate)
        carry_built = phase >= (9 + bit // 2)
        ripple = np.where(row % 3 == 1, carry, result)
        alu = (np.where(phase < 4, lhs, np.where(carry_built, ripple, gates)) >> bit) & 1
        self._execution_values = np.stack((memory, np.broadcast_to(registers, alu.shape), alu)).astype(np.float32).ravel()
        self._execution_frame = frame
        return self._execution_values

    def stage_map(self, frame):
        """The V5.3 stage atlas for close-up ground, the pits and pyramid cloth."""
        if not 0 <= frame < FRAME_COUNT:
            raise ValueError(f"frame must be in [0, {FRAME_COUNT - 1}]")
        atlas = np.zeros((ATLAS_SIZE[1], ATLAS_SIZE[0], 4), dtype=np.float32)
        macro = atlas[:, :MACRO_SIZE]
        macro[..., 0] = flag_states(frame, self.macro_delay)
        packet = np.mod(frame - self.bus_delay + 12.0, CLOCK_PERIOD) - 12.0
        payload = (self.instructions[int(frame // CLOCK_PERIOD) + CPU_HISTORY, 0, 5] & 255) / 255
        macro[..., 1] = self.macro_bus * (0.14 + (.55 + .29 * payload) * np.exp(-0.5 * (packet / 2.5) ** 2))
        macro[..., 2] = self.macro_kinds
        macro[..., 3] = self.macro_presence
        detail = atlas[:DETAIL_GRID, MACRO_SIZE:MACRO_SIZE + DETAIL_GRID]
        detail[..., 0] = np.where(self.detail_roles >= 0, np.take(hero_signals(frame), np.maximum(self.detail_roles, 0)),
                                  flag_states(frame, self.display_delay))
        detail[..., 2] = (ALU / BUS) * self.detail_presence
        detail[..., 3] = self.detail_presence
        atlas[:DETAIL_GRID, MACRO_SIZE + DETAIL_GRID:, 0] = flag_states(frame, self.terrace_delay)
        w, h = COURT_TILE
        court = self._execution_lookup(frame)[self._court_pixels]
        for i, tile in enumerate(court):
            y = DETAIL_GRID + (i // 3) * h
            x = MACRO_SIZE + (i % 3) * w
            atlas[y:y + h, x:x + w, 0] = tile
        return atlas

    def mid_stations(self):
        """Return stations on the surrounding plains. Courts use their own sunken geometry."""
        start_x, start_y = RANK_ORIGIN
        dx, dy = RANK_SPACING
        x, y = np.meshgrid(np.arange(start_x - 57 * dx, 248 + 57 * dx, dx),
                           np.arange(start_y, 850.0, dy))
        i, j = world_to_grid(x, y)
        kind = self.kind[j, i]
        cell_x = (x - ORIGIN[0]) % CELL
        cell_y = (y - ORIGIN[1]) % CELL
        clear_pyramid = ((np.abs(x) > PYRAMID_HALF + 19) |
                         (np.abs(y - PYRAMID_CENTER[1]) > PYRAMID_HALF + 16))
        clear_court = ((x < -70) | (x > 17) | (y < DISPLAY_Y[0] - 4) | (y > DISPLAY_Y[1] + 4))
        clear_core = (np.abs(x) > 316) | (y < 69) | (y > 431)
        present = (
            (kind >= CLOCK) & (kind <= IO) & (cell_x > 0.95) & (cell_x < CELL - 0.95)
            & (cell_y > 0.95) & (cell_y < CELL - 0.95) & clear_pyramid & clear_court & clear_core
        )
        return np.column_stack((x[present], y[present], np.zeros(present.sum()))).astype(np.float32)


@lru_cache(maxsize=320)
def cavalry_messengers(frame):
    """Twenty timed charges with an off-deck hidden interval at each loop seam."""
    time = frame / FPS
    riders = []
    for road, cross_y in enumerate((None, *CROSS_BUSES)):
        main = cross_y is None
        for sign in (1, -1):
            # Cross traffic passes through the gaps between the two spine columns.
            starts = (-9., 79., 164., 251.) if main else ((13.7, 17.9, 22.4), (13.7, 18.2, 22.65))[road - 1]
            sizes = (3, 3, 3, 2) if main else (3, 2, 2)
            carts = (0, 2) if main or sign > 0 else (1,)
            for packet, (start, size) in enumerate(zip(starts, sizes)):
                pace = 18.0 if main else 18.75
                length = 430. if main else 670.
                along = start + time * pace if main else length * .5 + (time - start) * pace
                for rank in range(size):
                    index = len(riders)
                    lag = (0., 6.6, 7.4)[rank]
                    flank = (0., -1.29, 1.29)[rank]
                    sway = time * 1.35 + index * .76
                    across = sign * (3.63 if main else 3.06) + flank + .13 * sin(sway)
                    distance = (along - lag + 14.) % (length + 28.) - 14.
                    start_edge = 6.2 if rank == 0 and packet in carts else 2.0
                    edge = max(0., min(1., (distance - start_edge) / 4.5, (length - 2.5 - distance) / 4.5))
                    visibility = edge * edge * (3 - 2 * edge)
                    start_of_deck = (32. if sign > 0 else 462.) if main else -sign * 335.
                    lane = start_of_deck + sign * distance
                    side_speed = .1755 * cos(sway)
                    (x, y), velocity = (((across, lane), (side_speed, sign * pace)) if main
                                        else ((lane, cross_y - across), (sign * pace, -side_speed)))
                    strength = .57 + .43 * exp(-.5 * (((frame - 5 * index + 12) % 24 - 12) / 2.1)**2)
                    riders.append(Messenger(x, y, time * 6.8 * pi + index * 1.62, strength,
                                             "main" if main else "cross", rank == 0 and packet in carts, rank == 0,
                                             velocity, visibility))
    return tuple(riders)


def export(atlas, destination):
    if destination.suffix == ".npy":
        np.save(destination, atlas, allow_pickle=False)
    else:
        from PIL import Image

        Image.fromarray(np.round(atlas[::-1] * 255).astype(np.uint8)).save(destination)


def self_test():
    from PIL import Image

    sim = Circuit()
    twin = Circuit()
    for a in range(256):
        for b in (0, 1, 47, 127, 183, 255):
            result, carries = ripple_add(a, b)
            assert result == (a + b) % 256 and carries[-1] == (a + b) // 256
    for f in (0, *ANCHORS, FRAME_COUNT - 1):
        atlas = sim.signal_map(f)
        assert atlas.shape == (VLSI_SIZE, VLSI_SIZE, 4) and atlas.dtype == np.float32
        assert atlas.flags.c_contiguous
        assert np.isfinite(atlas).all() and 0 <= atlas.min() <= atlas.max() <= 1
        np.testing.assert_array_equal(atlas, twin.update_floorplan(f))
        stage = sim.stage_map(f)
        assert stage.shape == (*ATLAS_SIZE[::-1], 4)
        for (x, y), flag in zip(HERO_GATE, hero_signals(f)):
            i, j = detail_to_grid(x, y)
            assert abs(stage[j, i + MACRO_SIZE, 0] - flag) < 1e-6
        # The center station in each court and its stage-atlas texel decode the same word.
        points = np.array([(pit.x, pit.y) for pit in PITS])
        states = sim.court_states(f, sim.court_addresses(points))
        w, h = COURT_TILE
        np.testing.assert_array_equal(states, [stage[DETAIL_GRID + j // 3 * h + h // 2,
                                                       MACRO_SIZE + j % 3 * w + w // 2, 0]
                                               for j in range(len(PITS))])
    for lhs, rhs, xor, intersection, carry, total, _ in sim.instructions.reshape(-1, 7):
        assert xor == lhs ^ rhs and intersection == lhs & rhs
        assert total == (lhs + rhs) & 0xffff and (xor ^ (carry << 1)) & 0xffff == total
    dawn = sim.signal_map(ANCHORS[-1])
    assert np.count_nonzero(dawn[..., 0] != dawn[:, ::-1, 0]) > VLSI_SIZE**2 // 8
    for trunk in (VLSI_BUS_X, VLSI_BUS_Y, VLSI_JUNCTION):
        packets = dawn[..., 1][dawn[..., 2] == np.float32(trunk)]
        assert np.count_nonzero(packets > .28) > 50 and np.count_nonzero(packets < .08) > 50
    filled = np.count_nonzero(atlas[..., 3]) / VLSI_SIZE**2
    assert .88 <= filled <= .92, filled
    for kind in (.25, .44, .61, VLSI_BUS_X, VLSI_BUS_Y, VLSI_JUNCTION):
        assert np.count_nonzero(atlas[..., 2] == np.float32(kind)) > 1000
    np.testing.assert_array_equal(atlas[..., 2], atlas[..., 2][:, ::-1])
    reserved = (670., 960., 220., 630.)
    placements = sim.relief_placements((reserved,))
    twin.update_floorplan(ANCHORS[-1])
    twin_placements = twin.relief_placements((reserved,))
    instance_count = sum(map(len, placements.values()))
    assert 40_000 <= instance_count <= 70_000
    for name, rows in placements.items():
        np.testing.assert_array_equal(rows, twin_placements[name])
        assert rows.size and np.isfinite(rows).all() and np.all(rows[:, 2:5] > 0)
        centers = rows[:, :2]
        radius = np.linalg.norm(centers - PYRAMID_CENTER, axis=1)
        assert np.all((VLSI_RELIEF_RADII[0] <= radius) & (radius <= VLSI_RELIEF_RADII[1]))
        half = np.where(rows[:, 5:6] > 0, rows[:, 2:4][:, ::-1], rows[:, 2:4]) * .5
        for x0, x1, y0, y1 in (reserved, *_cpu_clearances()):
            overlaps = (centers + half > (x0, y0)) & (centers - half < (x1, y1))
            assert not overlaps.all(axis=1).any(), name
    near = np.concatenate(tuple(placements.values()))[:, :2] - PYRAMID_CENTER
    near = near[np.linalg.norm(near, axis=1) < 600.]
    assert all(np.count_nonzero((near[:, 0] * x > 0) & (near[:, 1] * y > 0)) > 80
               for x in (-1, 1) for y in (-1, 1)), "The relief must reach every side of the core."
    assert sum(len(placements[name]) for name in ("Signal pylon", "Signal beacon")) >= 200
    assert np.count_nonzero((atlas[..., 0] > .5) != (sim.update_floorplan(FRAME_COUNT - 2)[..., 0] > .5)) > 100
    assert hero_signals(ANCHORS[0]) == (1, 1, 0)
    assert hero_signals(66)[2] == 0 and 0 < hero_signals(68)[2] < 0.5 and hero_signals(70)[2] == 1
    assert not np.array_equal(sim.signal_map(180), sim.signal_map(181))
    assert np.ptp([c.y for c in cavalry_messengers(420)]) > 100
    for f in range(0, FRAME_COUNT, 12):
        couriers = cavalry_messengers(f)
        assert len(couriers) == 50 and sum(rider.chariot for rider in couriers) == 10
        centers = np.array([(rider.x, rider.y) for rider in couriers if rider.visibility > .01])
        lag = centers[:, None, :] - centers[None, :, :]
        assert np.min(np.sum(lag**2, axis=-1) + np.eye(len(centers)) * 100) > 2.4**2
    assert len(sim.mid_stations()) >= 16_000
    north = PYRAMID_CENTER[1]
    assert wave_delay(1400, north) > wave_delay(900, north) > wave_delay(400, north)
    x = np.arange(500, 1300, .8)
    delays = wave_delay(x, north, jitter=True)
    assert np.max(np.abs(delays - wave_delay(x, north))) <= 1.3
    states = flag_states(1020, wave_delay(x, north))
    assert np.count_nonzero((states[1:] >= .5) != (states[:-1] >= .5)) < 8
    with tempfile.TemporaryDirectory() as directory:
        png, raw = (Path(directory) / name for name in ("test.png", "test.npy"))
        export(atlas, png)
        export(atlas, raw)
        np.testing.assert_array_equal(np.load(raw, allow_pickle=False), atlas)
        np.testing.assert_allclose(np.asarray(Image.open(png))[::-1] / 255, atlas, atol=0.5 / 255 + 1e-7)
    print(f"Circuit checks passed. {VLSI_SIZE}×{VLSI_SIZE} RGBA, {filled:.1%} filled bays, "
          f"{len(sim.mid_stations()):,} instanced stage stations and {instance_count:,} test die placements.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.test:
        self_test()
    if args.out:
        if args.out.suffix not in (".png", ".npy") or not 0 <= args.frame < FRAME_COUNT:
            parser.error(f"Use a .png or .npy destination and a frame between 0 and {FRAME_COUNT - 1}.")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        export(Circuit().signal_map(args.frame), args.out)
    if not (args.test or args.out):
        parser.error("Use --test or --out.")


if __name__ == "__main__":
    main()
