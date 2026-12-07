"""Render the static GLSL sky to linear HDR, with a headless NumPy evaluator."""
from pathlib import Path

import numpy as np

SKY_SIZE = 4096, 2048
SOLAR_RADII = np.radians((8.55, 6.05, 4.35))
STEEL_SKY = np.array((.24, .34, .50), dtype=np.float32)
LUMINANCE = np.array((.2126, .7152, .0722), dtype=np.float32)


def _direction(azimuth, altitude):
    az, alt = np.radians((azimuth, altitude))
    return np.array((np.cos(az) * np.cos(alt), np.sin(az) * np.cos(alt), np.sin(alt)))


SUNS = np.array([_direction(73, 5.3), _direction(55.8, 3.3), _direction(96.1, 5.9)], dtype=np.float32)
SOLAR_CENTERS = ((85.4, 4.6), (64.6, 7.45), (105.5, 3.9))


def _smooth(lo, hi, value):
    u = np.clip((value - lo) / (hi - lo), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _noise(x, y, repeat_x):
    def at(i, j):
        phase = np.sin(np.mod(i, repeat_x) * 127.1 + j * 311.7) * 43758.5453
        return phase - np.floor(phase)

    xi, yi = np.floor(x), np.floor(y)
    u, v = _smooth(0, 1, x - xi), _smooth(0, 1, y - yi)
    return ((1 - u) * at(xi, yi) + u * at(xi + 1, yi)) * (1 - v) + (
        (1 - u) * at(xi, yi + 1) + u * at(xi + 1, yi + 1)
    ) * v


def sky_numpy(size=SKY_SIZE):
    """Evaluate the sky without an OpenGL context or third-party dependencies."""
    width, height = size
    u = ((np.arange(width) + 0.5) / width)[None, :]
    rgba = np.ones((height, width, 4), dtype=np.float32)
    pixel_angle = max(2 * np.pi / width, np.pi / height)
    for start in range(0, height, 96):
        stop = min(start + 96, height)
        v = ((np.arange(start, stop) + 0.5) / height)[:, None]
        rgba[start:stop, :, :3] = _sky_rows(u, v, pixel_angle)
    return rgba


def _sky_rows(u, v, pixel_angle):
    azimuth, altitude = (0.5 - u) * 2 * np.pi, (v - 0.5) * np.pi
    x, y, z = np.cos(azimuth) * np.cos(altitude), np.sin(azimuth) * np.cos(altitude), np.sin(altitude)
    above = np.maximum(z, 0)
    dots = [sx * x + sy * y + sz * z for sx, sy, sz in SUNS]
    facing = np.maximum(dots[0], 0) ** 7
    zenith = np.array((0.020, 0.032, 0.070))
    horizon = np.array((0.29, 0.20, 0.165)) + facing[..., None] * np.array((1.24, 0.46, 0.085))
    color = zenith + (horizon - zenith) * np.exp(-4.7 * above[..., None])
    layer = altitude + 0.052 * (_noise(u * 18, altitude * 10 + 26, 18) - 0.5)
    fbm = (0.53 * _noise(u * 33, layer * 53 + 19, 33)
           + 0.28 * _noise(u * 72, layer * 103 + 52, 72)
           + 0.13 * _noise(u * 144, layer * 191 + 72, 144))
    clouds = _smooth(0.42, 0.66, fbm) * _smooth(0.009, 0.059, above) * (1 - _smooth(0.41, 0.72, above))
    edge = (_smooth(0.4, 0.49, fbm) * (1 - _smooth(0.5, 0.6, fbm))
            * _smooth(0.03, 0.10, above) * np.exp(-3.2 * above))
    cloud_color = np.array((0.042, 0.039, 0.057)) + 0.075 * facing[..., None]
    color += (cloud_color - color) * (0.83 * clouds[..., None])
    color += ((0.25 + 0.85 * facing) * edge)[..., None] * (0.46, 0.21, 0.08)
    color *= (0.115 + 0.885 * np.exp(-9 * np.maximum(-altitude, 0)))[..., None]
    for i, (dot, radius, energy) in enumerate(zip(dots, SOLAR_RADII, (42, 12, 10))):
        angle = np.arccos(np.clip(dot, -1, 1))
        edge_width = 0.74 * pixel_angle
        disk = 1 - _smooth(radius - edge_width, radius + edge_width, angle)
        limb = 0.48 + 0.52 * np.sqrt(np.maximum(0, 1 - (angle / radius) ** 2))
        corona = np.exp(-0.5 * (angle / (2.0 * radius)) ** 2)
        halo = np.exp(-angle * (22 if i == 0 else 48))
        glow = energy * disk * limb + 0.29 * corona + (2.6 if i == 0 else 0.75) * halo
        color += glow[..., None] * (1.0, 0.57, 0.30)
    return color


def sky_glsl(size=SKY_SIZE):
    """Compile the atmosphere shader and read its floating point framebuffer."""
    import moderngl

    context = moderngl.create_standalone_context(require=330)
    try:
        program = context.program(
            vertex_shader="""#version 330
            const vec2 p[3] = vec2[3](vec2(-1,-1), vec2(3,-1), vec2(-1,3));
            void main() { gl_Position = vec4(p[gl_VertexID], 0, 1); }""",
            fragment_shader=Path(__file__).with_name("sky.glsl").read_text(),
        )
        program["resolution"].value = size
        program["sun_direction"].write(SUNS.tobytes())
        program["solar_radii"].value = SOLAR_RADII
        framebuffer = context.simple_framebuffer(size, components=4, dtype="f4")
        framebuffer.use()
        context.vertex_array(program, []).render(mode=moderngl.TRIANGLES, vertices=3)
        return np.frombuffer(framebuffer.read(components=4, dtype="f4"), dtype=np.float32).reshape(
            (size[1], size[0], 4)
        )
    finally:
        context.release()


def grade_plate(pixels, procedural):
    """Grade the real HDRI, smoothing the aerosol layer while retaining the solar core."""
    height, width = pixels.shape[:2]
    luminance = pixels[..., :3] @ LUMINANCE
    row, col = np.unravel_index(np.argmax(luminance), luminance.shape)
    x, y, z = SUNS[0]
    target_u = int((0.5 - np.arctan2(y, x) / (2 * np.pi)) * width)
    target_v = int((0.5 + np.arcsin(z) / np.pi) * height)
    rows = np.clip(np.arange(height) - (target_v - row), 0, height - 1)
    rotated = np.roll(pixels[rows, :, :3], target_u - col, axis=1)
    lightness = rotated @ LUMINANCE
    washed = rotated * .33 + lightness[..., None] * .67
    tint = np.array((0.87, 0.64, 0.42), dtype=np.float32)
    plate = np.ones_like(pixels)
    color = 10.0 * np.tanh(washed * tint * .73 / 10.0)
    # Smooth the low-energy HDR texture in both directions, with wrap at the azimuth seam.
    taps = ((-7, .09), (-3, .22), (0, .38), (3, .22), (7, .09))
    horizontal = sum(weight * np.roll(color, shift, axis=1) for shift, weight in taps)
    soft = sum(weight * horizontal[np.clip(np.arange(height) + shift, 0, height - 1)]
               for shift, weight in taps)
    core = _smooth(1.6, 5.3, lightness)[..., None]
    plate[..., :3] = .85 * (soft + core * (color - soft)) + .27 * procedural[..., :3]
    return plate


def ambient_sky(plate):
    """Preserve the HDRI's directional fill while reserving the solar energy for the sun lamps."""
    luminance = (plate[..., :3] @ LUMINANCE)[..., None]
    fill = plate.copy()
    fill[..., :3] = STEEL_SKY * (.32 + .70 * luminance / (.29 + luminance))
    return fill


def weather_weights(frame):
    """Blizzard, sandstorm, monsoon and dawn in authored 24 fps time."""
    gale, storm, dawn = (_smooth(lo, hi, frame) for lo, hi in ((244, 335), (532, 622), (864, 960)))
    return np.array((1 - gale, gale - storm, storm - dawn, dawn))


def solar_azimuth_sweep(frame):
    """Gentle continuous cloud drift across Beats 1-3 settling smoothly into the Beat 4 triple-sun alignment."""
    drift = np.radians(9.0 * (1.0 - _smooth(0.0, 996.0, frame)))
    return np.radians(46.0 * (1 - _smooth(728, 996, frame))) + drift


def _solar_radiance(u, altitude, pixel_angle):
    """Project boiling granules onto each visible stellar hemisphere."""
    azimuth = (.5 - u) * (2 * np.pi)
    x, y, z = np.cos(azimuth) * np.cos(altitude), np.sin(azimuth) * np.cos(altitude), np.sin(altitude)
    core = np.zeros((*x.shape, 3), dtype=np.float32)
    corona = np.zeros_like(core)
    for i, ((bearing, height), radius, energy) in enumerate(zip(SOLAR_CENTERS, SOLAR_RADII, (1., .90, .76))):
        sun = _direction(bearing, height)
        east = _direction(bearing + 90, 0)
        north = np.cross(sun, east)
        dot = sun[0] * x + sun[1] * y + sun[2] * z
        angle = np.arccos(np.clip(dot, -1, 1))
        edge = pixel_angle * .80
        inside = angle < radius + edge
        cx, cy, cz = x[inside], y[inside], np.broadcast_to(z, x.shape)[inside]
        u0 = (east[0] * cx + east[1] * cy) / np.sin(radius)
        v0 = (north[0] * cx + north[1] * cy + north[2] * cz) / np.sin(radius)
        rim = np.sqrt(np.maximum(0, 1 - u0 * u0 - v0 * v0))
        u1 = u0 + .17 * (_noise(4.3 * u0 + 17, 5.3 * v0 + 21 * i, 4096) - .5)
        v1 = v0 + .16 * (_noise(4.9 * u0 + 31, 4.6 * v0 + 7 * i, 4096) - .5)
        granules = (.48 * _noise(18.2 * u1, 18.2 * v1 + 41 * i, 4096)
                    + .34 * _noise(38 * u1 + 11, 34 * v1, 4096)
                    + .18 * _noise(78 * u1, 93 * v1 + 19, 4096))
        thread = _noise(8.9 * u1 + 6 * rim, 11.3 * v1 - 7.2 * rim + 29 * i, 4096)
        filaments = np.exp(-((thread - .53) / .108)**2)
        activity = _smooth(.25, .77, .75 * granules + .25 * filaments)
        limb = np.array((2.65, .30, .046), dtype=np.float32)
        interior = np.array((5.35, 2.45, .48), dtype=np.float32)
        light = limb + rim[:, None]**.69 * (interior - limb)
        light *= (.51 + .78 * activity[:, None])
        visible_edge = 1 - _smooth(radius - edge, radius + edge, angle[inside])
        core[inside] += energy * visible_edge[:, None] * light
        distance = np.maximum(0, angle - radius)
        halo = (.39 * np.exp(-distance / .013) + .31 * np.exp(-distance / .105)) * energy
        corona += halo[..., None] * (1., .160, .030)
    return core, corona


def weather_skies(plate):
    """Three sunless weather plates followed by the crimson triple-sun reveal."""
    height, width = plate.shape[:2]
    u = ((np.arange(width, dtype=np.float32) + .5) / width)[None, :]
    altitude = (((np.arange(height, dtype=np.float32) + .5) / height - .5) * np.pi)[:, None]
    core, corona = _solar_radiance(u, altitude, max(2 * np.pi / width, np.pi / height))
    # Organic 2D domain-warped multi-octave storm clouds (zero periodic sine-wave horizontal bands).
    warp_u = _noise(u * 14, altitude * 8 + 11, 14) - .5
    warp_v = _noise(u * 16 + 5.3, altitude * 9 + 23, 16) - .5
    cu = u + .042 * warp_u
    cv = altitude + .115 * warp_v
    dense = (
        .44 * _noise(cu * 24, cv * 14 + 7, 24)
        + .27 * _noise(cu * 48 + 3.1, cv * 28 + 4, 48)
        + .16 * _noise(cu * 96 + 7.7, cv * 56 + 16, 96)
        + .09 * _noise(cu * 192 + 1.9, cv * 112 + 31, 192)
        + .04 * _noise(cu * 360 + 4.2, cv * 210 + 9, 360)
    )
    veil = _smooth(.34, .70, dense)[..., None]
    edges = (_smooth(.32, .48, dense) * (1 - _smooth(.49, .68, dense)))[..., None]
    band = np.exp(-.5 * ((altitude - .043) / .121)**2)[..., None]
    natural = np.minimum(plate[..., :3] @ LUMINANCE, .28)[..., None] * .027
    apocalypse = ((.012, .009, .014) + band * (.245, .021, .012) * (1 - .74 * veil)
                  + edges * corona * .49)
    profiles = (
        ((.016, .024, .046) + band * (.033, .053, .080) * (1 - .73 * veil), 0., 0., 1.),
        ((.029, .017, .015) + band * (.26, .105, .036) * (1 - .73 * veil), 0., 0., 1.),
        ((.011, .016, .026) + band * (.028, .042, .060) * (1 - .82 * veil), 0., .03, 1.),
        (apocalypse + band * (.062, .006, .003) * (1 - veil), 1., 1., .77),
    )
    for sky, exposure, haze, obscuration in profiles:
        image = np.ones_like(plate)
        image[..., :3] = (sky + natural + core * exposure * (1 - obscuration * veil)
                           + corona * haze * (1 - .72 * veil))
        yield image


def inner_ridge_walk(vertices, columns):
    """Trace the near skyline crest along the northern arc of the existing height field."""
    grid = vertices.reshape(-1, columns, 3)
    angles = np.deg2rad(np.linspace(42, 133, 420))
    cols = np.rint(angles * columns / (2 * np.pi)).astype(int)
    crest = np.argmax(grid[:, cols, 2], axis=0)
    return grid[crest, cols].astype(float)


def _drainage_relief(height, radial_step, arc_step):
    """Accumulate downhill runoff on eight neighbors before cutting the channels."""
    rows, columns = height.shape
    ids = np.arange(rows * columns).reshape(rows, columns)
    downhill = np.full_like(height, .012)
    destination = ids.copy()
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
        length = np.hypot(dr * radial_step, dc * arc_step)
        slope = (height - np.roll(height, (dr, dc), axis=(0, 1))) / length
        if dr:
            slope[0 if dr > 0 else -1] = -np.inf
        faster = slope > downhill
        destination[faster] = np.roll(ids, (dr, dc), axis=(0, 1))[faster]
        downhill[faster] = slope[faster]
    destination = destination.ravel()
    draining = destination != ids.ravel()
    outlets = destination[draining]
    running = np.ones(rows * columns)
    drainage = running.copy()
    for _ in range(22):
        running = .91 * np.bincount(outlets, weights=running[draining], minlength=running.size)
        drainage += running
    cuts = np.log1p(np.maximum(drainage.reshape(height.shape) - 2.8, 0))
    banks = (np.roll(cuts, 1, axis=1) + np.roll(cuts, -1, axis=1)) * .5
    return .75 * cuts + .25 * banks


def eroded_basin_ranges():
    """Yield three continuous annular height fields and a closed indexed mesh for each."""
    # Radii, half-width, principal relief and angular/radial sampling in meters.
    layers = (
        ("Inner rocky foothills", 4230, 1560, 265, 2048, 160),
        ("Middle canyon ridges", 6650, 2130, 515, 1792, 140),
        ("Outer eroded peaks", 10050, 2940, 950, 1536, 120),
    )
    for layer, (name, radius, width, relief, columns, rows) in enumerate(layers):
        theta = np.linspace(0, 2 * np.pi, columns, endpoint=False)[None, :]
        run = np.linspace(-1, 1, rows)[:, None]
        bend = (190 * np.sin(theta * 3 + layer * 1.5) + 152 * np.cos(theta * 6 - layer)
                + 61 * np.sin(theta * 13 + .8 * layer))
        radial = radius + bend + run * width
        x, y = radial * np.cos(theta), radial * np.sin(theta)
        x += 85 * np.sin(theta * 13 + run * 3.5 + layer)
        y += 91 * np.cos(theta * 8 + run * 2.8 - layer)
        warp_x = _noise(x * .00082 + layer * 31, y * .00101, 4096) - .5
        warp_y = _noise(x * .00106 - 21, y * .00084 + 17 * layer, 4096) - .5
        folded = _noise(x * .0026 + 13, y * .0023 - layer * 31, 4096) - .5
        warped_x, warped_y = x + warp_x * 620 + folded * 124, y + warp_y * 525 - folded * 94
        mass = _noise(warped_x * .00061 + 19 * layer, warped_y * .00067, 4096)
        fbm = np.zeros_like(x)
        weight = np.ones_like(x)
        for frequency, gain in ((.0011, .46), (.0022, .27), (.0044, .15), (.0088, .083),
                                (.0176, .047), (.0352, .024), (.0704, .012)):
            grains = _noise(warped_x * frequency + layer * 13, warped_y * frequency * .87, 4096)
            ridge = 1 - np.abs(2 * grains - 1)
            fbm += gain * weight * ridge**1.47
            weight = .37 + .63 * ridge
        ridge_line = .16 * np.sin(theta * 11 + layer) + .09 * np.sin(theta * 25 + 1.2)
        profile = np.maximum(0, 1 - np.abs(run - ridge_line) ** 1.25)
        profile *= _smooth(-1.0, -.70, run) * (1 - _smooth(.73, 1.0, run))
        spurs = np.maximum(0, fbm - .31)**1.45
        summit = relief * (.39 + .62 * mass + .61 * fbm + .27 * spurs)
        floor = -225.0
        height = floor + (summit - floor) * profile
        channels = _drainage_relief(height, 2 * width / (rows - 1), 2 * np.pi * radius / columns)
        height -= channels * profile * (15 + .036 * relief)
        height[[0, -1], :] = floor
        verts = np.stack((x, y + 590.0, height), axis=-1).reshape(-1, 3)
        band, sector = np.indices((rows, columns))
        outer = (band + 1) % rows
        right = (sector + 1) % columns
        faces = np.stack((band * columns + sector, outer * columns + sector,
                          outer * columns + right, band * columns + right), axis=-1).reshape(-1, 4)
        yield name, verts.astype(np.float32), faces.astype(np.int32)
