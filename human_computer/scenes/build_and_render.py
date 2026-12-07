"""Build and render the 48-second Human Computer shot in Blender 5.3."""
import argparse
import json
from math import atan2, cos, exp, radians, sin
from pathlib import Path
import sys
from time import perf_counter

import bpy
from mathutils import Euler, Matrix, Quaternion, Vector
import numpy as np

sys.dont_write_bytecode = True
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from scenes.camera_rig import (  # noqa: E402
    ANCHORS, CLIP_END, CLIP_START, FPS, FRAME_COUNT, RESOLUTION, SENSOR_WIDTH, camera_pose, focus_settings,
    picture_fade,
)
from shaders.atmosphere import (  # noqa: E402
    SUNS, ambient_sky, eroded_basin_ranges, grade_plate, inner_ridge_walk, sky_glsl, sky_numpy,
    solar_azimuth_sweep, weather_skies, weather_weights,
)
from shaders.materials import (  # noqa: E402
    airborne_mote, asset_material, cauldron_volume, cloud_gobo, die_plinth_material, die_slate_material,
    display_stone, drifting_dust,
    flag_cloth, ground_material, hero_brazier_material, hoof_dust, image_file, lightning_plasma, math, rain_water,
    remap, ridge_material,
    set_input, snow_drift_material, solid, spine_paving, stone_material, wire_material,
)
from sim.circuit_sim import (  # noqa: E402
    ATLAS_SIZE, REGIMENT_FADE, VLSI_SIZE, Circuit, cavalry_messengers, flag_states, hero_signals,
    musical_drive, wave_delay,
)
from sim.stage_layout import (  # noqa: E402
    CAUSEWAY_DECK, CAUSEWAY_WIDTH, CROSS_BUSES, HERO_GATE, PITS, PYLONS, PYRAMID_CENTER, PYRAMID_TOP,
    deck_height, display_height, display_stations, pit_stations, pyramid_stations,
)
from wlib.cavalry import (  # noqa: E402
    build_charge_pennant, build_chariot, copy_horse, load_horse, saddle_harness, update_charge_pennant,
)
from wlib.dae_loader import ASSETS  # noqa: E402
from wlib.geometry import MeshBuilder, R, T, oval  # noqa: E402
from wlib.pyramid import (  # noqa: E402
    DISPLAY_BRAZIER, DISPLAY_BRAZIER_HEIGHT, build_basin_relief, build_die_modules, build_display_foreground,
    build_display_hearth, build_display_snowdrifts, build_great_wall, build_pyramid, imported_structure,
)
from wlib.weather_vfx import generate_bolt_tree, lens_weather_plates, rain_spindle, rain_squall, snow_flutter, tube_geometry
from wlib.soldier import (  # noqa: E402
    RANK_WIND_PHASES, SIGNAL_FLAG_SCALE, SIGNAL_HANDS, build_flag, build_hero_fittings, build_soldier, move_hero_arms,
    signal_arm_angle, signal_flag_angles, signal_grip, update_hero_flag,
)

SEED = 2606
SHUTTER = .45
BLIZZARD_WIND = (.91, .38, -.17)
LIGHTNING_FRAMES = 648, 768, 822


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", help="Comma-separated output frame indices, defaults to the four anchor times.")
    parser.add_argument("--start", type=int)
    parser.add_argument("--end", type=int)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--noise-threshold", type=float, default=0.032,
                        help="Cycles adaptive sampling noise threshold (0 disables adaptive sampling).")
    parser.add_argument("--fps", type=int, choices=(FPS, 30, 60), default=FPS)
    parser.add_argument("--res", default=f"{RESOLUTION[0]}x{RESOLUTION[1]}")
    parser.add_argument("--mode", choices=("final", "clay", "wireframe"), default="final")
    parser.add_argument("--device", choices=("auto", "OPTIX", "CUDA", "HIP", "METAL", "CPU"), default="auto")
    parser.add_argument("--sky", choices=("auto", "glsl", "numpy"), default="auto")
    parser.add_argument("--no-motion-blur", action="store_true", help="Evaluate the center frame only.")
    parser.add_argument("--out-dir", type=Path, default=PROJECT / "renders/anchors/v15_1")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    try:
        size = tuple(map(int, args.res.lower().split("x")))
        if len(size) != 2 or min(size) <= 0 or args.samples <= 0 or args.noise_threshold < 0:
            raise ValueError("Resolution must be WIDTHxHEIGHT, samples positive, noise-threshold >= 0.")
        if (args.start is None) != (args.end is None) or (args.frames and args.start is not None):
            raise ValueError("Use --frames or specify both --start and --end.")
        if args.frames is not None:
            frames = tuple(dict.fromkeys(map(int, args.frames.split(","))))
        elif args.start is not None:
            frames = tuple(range(args.start, args.end + 1))
        else:
            frames = tuple(frame * args.fps // FPS for frame in ANCHORS)
        last = FRAME_COUNT * args.fps // FPS - 1
        if not frames or min(frames) < 0 or max(frames) > last:
            raise ValueError(f"Frames must be between 0 and {last} and in valid order.")
    except ValueError as exc:
        parser.error(str(exc))
    args.frames, args.res = frames, size
    args.out_dir = args.out_dir.resolve()
    return args


def configure_cycles(scene, choice, samples, noise_threshold=0.032):
    scene.render.engine = "CYCLES"
    config = scene.cycles
    config.device = "CPU"
    label = "CPU"
    if choice != "CPU":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        backends = ("OPTIX", "CUDA", "HIP", "METAL") if choice == "auto" else (choice,)
        last_error = None
        for backend in backends:
            try:
                prefs.compute_device_type = backend
                prefs.refresh_devices()
                devices = [device for device in prefs.devices if device.type == backend]
                if devices:
                    for device in prefs.devices:
                        device.use = device.type == backend
                    config.device = "GPU"
                    label = f"{backend} / " + ", ".join(device.name for device in devices)
                    break
            except (RuntimeError, TypeError, ValueError) as exc:
                last_error = exc
        if config.device != "GPU":
            if choice != "auto":
                detail = f" ({last_error})" if last_error else ""
                raise RuntimeError(f"No Cycles {choice} device was found{detail}.")
            print("No GPU backend (OPTIX/CUDA/HIP/METAL) available. Rendering on CPU.", flush=True)
    config.samples = samples
    config.seed = SEED
    config.use_adaptive_sampling = noise_threshold > 0
    if noise_threshold > 0:
        config.adaptive_threshold = noise_threshold
    config.use_denoising = True
    config.denoiser = "OPENIMAGEDENOISE"
    config.denoising_use_gpu = config.device == "GPU"
    scene.render.compositor_device = config.device
    config.max_bounces = 6
    config.diffuse_bounces = 2
    config.glossy_bounces = 2
    config.transparent_max_bounces = 4
    config.volume_bounces = 0
    config.volume_max_steps = 36
    config.volume_step_rate = 4.0
    config.sample_clamp_direct = 10.0
    config.sample_clamp_indirect = 6.0
    scene.render.use_persistent_data = True
    adapt = f"adaptive={noise_threshold}" if noise_threshold > 0 else "adaptive=off"
    print(f"Cycles device: {label}. OIDN enabled, {samples} samples ({adapt}).", flush=True)
    return label


def collection(scene, name):
    layer = bpy.data.collections.new(name)
    scene.collection.children.link(layer)
    return layer


def float_image(name, size, alpha=False):
    image = bpy.data.images.new(name, *size, alpha=alpha, float_buffer=True)
    image.alpha_mode = "CHANNEL_PACKED"
    image.colorspace_settings.name = "Non-Color"
    return image


def upload(image, pixels):
    image.pixels.foreach_set(np.ascontiguousarray(pixels, dtype=np.float32).ravel())
    image.update()
    image.update_tag()


def world_setup(scene, args):
    hdri = image_file(ASSETS / "polyhaven/industrial_sunset_puresky_2k.exr")
    size = tuple(hdri.size)
    pixels = np.empty(size[0] * size[1] * 4, dtype=np.float32)
    hdri.pixels.foreach_get(pixels)
    backend = "NumPy"
    if args.sky != "numpy":
        try:
            planet = sky_glsl(size)
            backend = "GLSL"
        except Exception as exc:
            if args.sky == "glsl":
                raise
            print(f"GLSL sky unavailable ({exc}). Using the NumPy solar layer.", flush=True)
            planet = sky_numpy(size)
    else:
        planet = sky_numpy(size)
    plate = grade_plate(pixels.reshape(size[1], size[0], 4), planet)
    fill_plate = float_image("Industrial Sunset / steel-indigo diffuse fill", size)
    upload(fill_plate, ambient_sky(plate))
    world = bpy.data.worlds.new("Trisolaran dawn")
    scene.world = world
    world.use_nodes = True
    tree = world.node_tree
    environment = tree.nodes.new("ShaderNodeTexEnvironment")
    environment.image = fill_plate
    environment.interpolation = "Linear"
    ambient = tree.nodes.get("Background")
    tint = tree.nodes.new("ShaderNodeMixRGB")
    tint.blend_type = "MULTIPLY"
    tint.inputs[0].default_value = 1.
    set_input(tree, tint.inputs[1], environment.outputs[0])
    set_input(tree, ambient.inputs["Color"], tint.outputs[0])
    sky_background = tree.nodes.new("ShaderNodeBackground")
    direction = tree.nodes.new("ShaderNodeTexCoord").outputs["Generated"]
    sweep = tree.nodes.new("ShaderNodeVectorRotate")
    sweep.rotation_type = "AXIS_ANGLE"
    sweep.inputs["Axis"].default_value = (0, 0, 1)
    set_input(tree, sweep.inputs["Vector"], direction)
    skies = []
    for season, pixels in zip(("Steel-charcoal twilight", "Ochre gale", "Charcoal monsoon", "Triple-sun apocalypse"),
                              weather_skies(plate)):
        sky_environment = tree.nodes.new("ShaderNodeTexEnvironment")
        sky_environment.image = float_image(season, size)
        sky_environment.interpolation = "Linear"
        set_input(tree, sky_environment.inputs["Vector"], sweep.outputs[0])
        upload(sky_environment.image, pixels)
        skies.append(sky_environment.outputs[0])
    surface, *following = skies
    transitions = []
    for sky in following:
        blend = tree.nodes.new("ShaderNodeMixRGB")
        set_input(tree, blend.inputs[1], surface)
        set_input(tree, blend.inputs[2], sky)
        transitions.append(blend.inputs[0])
        surface = blend.outputs[0]
    set_input(tree, sky_background.inputs["Color"], surface)
    light_path = tree.nodes.new("ShaderNodeLightPath")
    select = tree.nodes.new("ShaderNodeMixShader")
    for socket, value in zip(select.inputs, (light_path.outputs["Is Camera Ray"],
                                            ambient.outputs[0], sky_background.outputs[0])):
        set_input(tree, socket, value)
    set_input(tree, tree.nodes.get("World Output").inputs[0], select.outputs[0])
    return (f"Poly Haven atmospheric texture + {backend} fill, procedural solar plates",
            ambient.inputs["Strength"], tint.inputs[2], transitions, sweep.inputs["Angle"],
            sky_background.inputs["Strength"])


def light(layer, name, kind, color, energy, location, radius=0.25):
    data = bpy.data.lights.new(name, kind)
    data.color = color
    data.energy = energy
    if kind == "POINT":
        data.shadow_soft_size = radius
    obj = bpy.data.objects.new(name, data)
    layer.objects.link(obj)
    obj.location = location
    return obj


def sun_setup(layer):
    for i, (direction, energy, color, size) in enumerate(zip(
        SUNS, (3.20, 0.075, 0.035), ((1, 0.72, 0.36), (1, 0.79, 0.57), (0.72, 0.77, 1)),
        (0.42, 1.4, 1.75),
    )):
        obj = light(layer, f"Dawn sun {i + 1}", "SUN", color, energy, (0, 0, 20))
        if i == 0:
            key = obj.data
        obj.rotation_euler = (-Vector(direction)).to_track_quat("-Z", "Y").to_euler()
        obj.data.angle = radians(size)
    bounce = light(layer, "Steel sky bounce from the court paving", "AREA", (.74, .84, 1), 1050, (-2.9, -10, 7.6))
    bounce.data.shape = "DISK"
    bounce.data.size = 6.2
    bounce.rotation_euler = (Vector((-12, 3.0, 2.45)) - bounce.location).to_track_quat("-Z", "Y").to_euler()
    return key


def compositor(scene):
    tree = bpy.data.node_groups.new("V7 finish / anamorphic optics and 35 mm grain", "CompositorNodeTree")
    scene.compositing_node_group = tree
    tree.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    output = tree.nodes.new("NodeGroupOutput")
    layers = tree.nodes.new("CompositorNodeRLayers")
    # Cycles integrates the dust. A second screen-space depth tint would double the haze
    # and leave mottled boundaries when a camera sample scatters before hitting the terrain.
    # Clamp extreme HDR fireflies before glare so a single spike can never flood the frame.
    pre_rgb = tree.nodes.new("CompositorNodeSeparateColor")
    set_input(tree, pre_rgb.inputs["Image"], layers.outputs["Image"])
    clamped = tree.nodes.new("CompositorNodeCombineColor")
    for ch in ("Red", "Green", "Blue"):
        lo = math(tree, "MAXIMUM", pre_rgb.outputs[ch], 0.0)
        hi = math(tree, "MINIMUM", lo, 10.0)
        set_input(tree, clamped.inputs[ch], hi)
    set_input(tree, clamped.inputs["Alpha"], pre_rgb.outputs["Alpha"])

    streaks = tree.nodes.new("CompositorNodeGlare")
    streaks.inputs["Type"].default_value = "Streaks"
    streaks.inputs["Streaks"].default_value = 2
    streaks.inputs["Streaks Angle"].default_value = 0.0
    streaks.inputs["Threshold"].default_value = 2.2
    streaks.inputs["Strength"].default_value = .22
    streaks.inputs["Color Modulation"].default_value = .07
    set_input(tree, streaks.inputs["Image"], clamped.outputs["Image"])
    glare = tree.nodes.new("CompositorNodeGlare")
    glare.inputs["Type"].default_value = "Fog Glow"
    glare.inputs["Threshold"].default_value = 1.7
    glare.inputs["Strength"].default_value = .18
    glare.inputs["Size"].default_value = .57
    set_input(tree, glare.inputs["Image"], streaks.outputs["Image"])
    lens = tree.nodes.new("CompositorNodeLensdist")
    lens.inputs["Distortion"].default_value = -.008
    lens.inputs["Dispersion"].default_value = .0025
    lens.inputs["Fit"].default_value = True
    set_input(tree, lens.inputs["Image"], glare.outputs["Image"])
    # Let HDR sources drive glare first, then compress the hottest pixels for the display.
    channels = tree.nodes.new("CompositorNodeSeparateColor")
    set_input(tree, channels.inputs["Image"], lens.outputs["Image"])
    red, green, blue = (channels.outputs[name] for name in ("Red", "Green", "Blue"))
    peak = math(tree, "MAXIMUM", math(tree, "MAXIMUM", red, green), blue)
    excess = math(tree, "MAXIMUM", math(tree, "SUBTRACT", peak, 3.8), 0.0)
    reduction = math(tree, "DIVIDE", math(tree, "MULTIPLY", excess, excess),
                     math(tree, "ADD", 2.05, excess))
    shoulder = math(tree, "SUBTRACT", 1.0, math(tree, "DIVIDE", reduction, peak))
    ellipse = tree.nodes.new("CompositorNodeEllipseMask")
    ellipse.inputs["Position"].default_value = (0.5, 0.505)
    ellipse.inputs["Size"].default_value = (0.87, 0.81)
    blur = tree.nodes.new("CompositorNodeBlur")
    blur.inputs["Size"].default_value = (scene.render.resolution_x * 0.27, scene.render.resolution_y * 0.30)
    set_input(tree, blur.inputs["Image"], ellipse.outputs["Mask"])
    factor = math(tree, "MULTIPLY_ADD", blur.outputs["Image"], 0.19)
    factor.node.inputs[2].default_value = 0.79
    grain = tree.nodes.new("CompositorNodeImage")
    grain.image = float_image("35 mm / animated linear grain gain",
                              (scene.render.resolution_x, scene.render.resolution_y))
    grade = tree.nodes.new("ShaderNodeMix")
    grade.data_type = "RGBA"
    grade.blend_type = "MULTIPLY"
    grade.inputs[0].default_value = 1.0
    set_input(tree, grade.inputs[6], lens.outputs["Image"])
    optical_gain = math(tree, "MULTIPLY", shoulder, factor)
    set_input(tree, grade.inputs[7], math(tree, "MULTIPLY", optical_gain, grain.outputs["Image"]))
    size = scene.render.resolution_x, scene.render.resolution_y
    half = tuple((length + 1) // 2 for length in size)
    plates, sockets = [], []
    for name in ("Lens frost / ice ferns", "Wet lens / XY pixel offsets", "Wet lens / soft glass sheen"):
        image = tree.nodes.new("CompositorNodeImage")
        image.image = float_image(name, half, alpha=True)
        plates.append(image.image)
        scale = tree.nodes.new("CompositorNodeScale")
        scale.inputs["Type"].default_value = "Relative"
        scale.inputs["X"].default_value = size[0] / half[0]
        scale.inputs["Y"].default_value = size[1] / half[1]
        set_input(tree, scale.inputs["Image"], image.outputs["Image"])
        sockets.append(scale.outputs["Image"])
    frost, offset, droplets = sockets
    displace = tree.nodes.new("CompositorNodeDisplace")
    set_input(tree, displace.inputs["Image"], grade.outputs[2])
    set_input(tree, displace.inputs["Displacement"], offset)
    surface = displace.outputs["Image"]
    for plate in (droplets, frost):
        composite = tree.nodes.new("CompositorNodeAlphaOver")
        composite.inputs["Straight Alpha"].default_value = True
        set_input(tree, composite.inputs["Background"], surface)
        set_input(tree, composite.inputs["Foreground"], plate)
        surface = composite.outputs["Image"]
    fade = tree.nodes.new("ShaderNodeMix")
    fade.data_type = "RGBA"
    fade.inputs[0].default_value = 1
    fade.inputs[6].default_value = (0, 0, 0, 1)
    set_input(tree, fade.inputs[7], surface)
    set_input(tree, output.inputs["Image"], fade.outputs[2])
    return fade.inputs[0], grain.image, plates


def update_grain(image, frame):
    """A repeatable exposure variation per output pixel, refreshed even on out-of-order renders."""
    width, height = image.size
    rng = np.random.default_rng(SEED + frame)
    grain = rng.standard_normal((height, width), dtype=np.float32)
    np.clip(grain, -2.4, 2.4, out=grain)
    rgba = np.ones((height, width, 4), dtype=np.float32)
    rgba[..., :3] += grain[..., None] * .022
    upload(image, rgba)


def asset_palettes(signal):
    armor = [
        asset_material("Lacquered Han lamellar", "lamellar_01_lacquered_01.png",
                       spec="lamellar_02_spec.png", tint=(.52, .44, .37, 1)),
        asset_material("Iron Han lamellar", "lamellar_02_iron_01.png",
                       spec="lamellar_02_spec.png", tint=(.54, .48, .43, 1)),
        asset_material("Han officer and courier", "hero_han_xin.png", normal="hero_norm.png",
                       spec="hero_spec.png", tint=(.65, .53, .44, 1)),
    ]
    helmet = solid("Weathered dark helmet bronze", (.075, .060, .041), .33, .65, 74)
    metal = solid("Aged lantern bronze", (.178, .104, .045), .57, .46, 36)
    pole = solid("Weathered brown flag poles", (.091, .056, .030), 0, .86, 34)
    fabrics = solid("Faded imperial burgundy", (.086, .018, .012), 0, .91, 4)
    stone = [
        stone_material("Dark flaked ramparts", (.087, .066, .049)),
        stone_material("Weathered joint and edge stone", (.109, .085, .063)),
        stone_material("Traffic-worn slate", (.114, .086, .059)),
        solid("High bus timber", (.104, .069, .042), 0, .87, 6.5, rain=True), metal, fabrics,
        stone_material("Sunken formations / slate", (.093, .068, .046), signal, "pit"),
        stone_material("CPU treads / umber sandstone", (.093, .068, .051), signal, "terrace"),
    ]
    structures = [
        asset_material("Han structural atlas", "han_struct.png", normal="han_struct_norm.png",
                       spec="han_struct_spec.png", tint=(.61, .54, .44, 1)),
        asset_material("Han pavilion atlas", "han_struct_02.png", normal="han_struct_02_norm.png",
                       spec="han_struct_02_spec.png", tint=(.58, .52, .44, 1)),
        asset_material("Han bronze cauldron", "han_temple_cauldron.png", tint=(.73, .57, .41, 1), rough=.48),
    ]
    fire = [solid("Incandescent crimson-amber fire", (1, .15, .022), rough=.72, emission=10.4),
            solid("Orange-gold fire heart", (1, .52, .11), rough=.60, emission=20.0)]
    fabrics = tuple((flag_cloth(white), flag_cloth(white, hem=True)) for white in (False, True))
    return armor, helmet, (pole, metal), stone, structures, fire, fabrics


def add_geometry(layer, name, mesh, at=(0, 0, 0), parent=None):
    obj = bpy.data.objects.new(name, mesh)
    layer.objects.link(obj)
    obj.parent = parent
    obj.location = at
    return obj


def _geo_object(tree, obj):
    node = tree.nodes.new("GeometryNodeObjectInfo")
    node.transform_space = "ORIGINAL"
    node.inputs["Object"].default_value = obj
    return node


def close_soldiers(layer, armor, helmet, poles, fabrics, display, indices, yaw):
    lacquer = solid("Close Qin lames / rubbed dark lacquer", (.043, .032, .023), .21, .48, 77)
    bronze = solid("Close Qin edges / worked bronze", (.235, .136, .058), .79, .39, 88)
    wrap = solid("Close Qin helmet lining / coarsely woven indigo", (.024, .022, .025), 0, .91, 91)
    rope = solid("Close flag lashings / hemp", (.17, .119, .067), 0, .84, 182)
    fittings = (lacquer, bronze, poles[0], wrap)
    armor_parts, spear = build_hero_fittings()
    templates = []
    for label, builder in (("Layered pauldrons, lames and helmet peak", armor_parts), ("Bronze ge halberd", spear)):
        source = builder.to_blender(label, layer, fittings)
        templates.append((label, source.data))
        bpy.data.objects.remove(source, do_unlink=True)
    stations = [(label, (x, y, display_height(x)), heading)
                for label, (x, y), heading in zip(("Input A", "Input B", "AND output"), HERO_GATE, (1.54, 1.46, 1.50))]
    stations.extend((f"Display front rank {i + 1}", display[k, :3], yaw[k]) for i, k in enumerate(indices))
    soldiers = []
    for i, (role, position, heading) in enumerate(stations):
        parts = build_soldier("trooper", armor[i % 2], helmet, layer, role, detail=True, signaling=True)
        origin = Vector(position)
        origin.z += .012
        for obj in (parts.body, parts.helmet):
            obj.location, obj.rotation_euler.z = origin, heading
        parts.helmet.parent = parts.body
        parts.helmet.location = (0, 0, 0)
        parts.helmet.rotation_euler.z = 0
        for label, mesh in templates:
            add_geometry(layer, f"{role} / {label}", mesh, parent=parts.body)
        flags = []
        for (hand, side), fabric, arm in zip(SIGNAL_HANDS, fabrics, parts.arms):
            flag = build_flag(f"{role} / {hand}_flag", layer, (*poles, *fabric, rope),
                              detail=True, phase=.71 * i + .92 * side)
            flag.parent = parts.body
            flag.location = arm.grip
            flag.scale = (SIGNAL_FLAG_SCALE,) * 3
            flags.append(flag)
        soldiers.append((parts, tuple(flags)))
    return soldiers


def station_offset(local, yaw):
    x, y, z = np.moveaxis(local, -1, 0)
    cos, sin = np.cos(yaw), np.sin(yaw)
    return np.column_stack((x * cos - y * sin, x * sin + y * cos, np.broadcast_to(z, yaw.shape)))


def write_station_vectors(mesh, name, values):
    mesh.attributes[name].data.foreach_set("vector", np.ascontiguousarray(values, dtype=np.float32).ravel())


def regiment(layer, circuit, template, flags, display, close_indices):
    earth = circuit.mid_stations()
    earth = np.column_stack((earth, np.zeros(len(earth), dtype=np.float32)))
    groups = (display, pit_stations(), pyramid_stations(), earth)
    points = np.concatenate(groups).astype(np.float32)
    mesh = bpy.data.meshes.new("Station locations and hinge motion")
    mesh.vertices.add(len(points))
    mesh.vertices.foreach_set("co", np.ascontiguousarray(points[:, :3]).ravel())
    rng = np.random.default_rng(SEED)
    yaw = points[:, 3] + rng.uniform(-.13, .13, len(points))
    lod_bias = np.repeat([0, 0, 62, 0], [len(g) for g in groups])
    occupied = np.ones(len(points), dtype=np.float32)
    occupied[close_indices] = 0
    for name, values in (("heading", yaw), ("lod_seed", rng.uniform(0, 1, len(points))),
                         ("far_body", occupied), ("lod_bias_m", lod_bias)):
        attr = mesh.attributes.new(name, "FLOAT", "POINT")
        attr.data.foreach_set("value", np.ascontiguousarray(values, dtype=np.float32))
    wind_phase = mesh.attributes.new("wind_phase", "INT", "POINT")
    wind_phase.data.foreach_set("value", np.arange(len(points), dtype=np.int32) % RANK_WIND_PHASES)
    for (hand, _), arm in zip(SIGNAL_HANDS, template.arms):
        for name in ("shoulder", "grip", "arm_euler", "flag_euler", "flag_scale"):
            mesh.attributes.new(f"{hand}_{name}", "FLOAT_VECTOR", "POINT")
        write_station_vectors(mesh, f"{hand}_shoulder", station_offset(arm.shoulder, yaw))
    mesh.update()
    obj = add_geometry(layer, "Qin formations / display, pits, CPU and outer plain", mesh)
    tree = bpy.data.node_groups.new("Qin bodies, articulated arms and paired cloth flag instances", "GeometryNodeTree")
    for direction in ("INPUT", "OUTPUT"):
        tree.interface.new_socket(name="Geometry", in_out=direction, socket_type="NodeSocketGeometry")
    source = tree.nodes.new("NodeGroupInput").outputs["Geometry"]
    output = tree.nodes.new("NodeGroupOutput").inputs["Geometry"]
    position = tree.nodes.new("GeometryNodeInputPosition").outputs[0]
    dist = tree.nodes.new("ShaderNodeVectorMath")
    dist.operation = "DISTANCE"
    set_input(tree, dist.inputs[0], position)

    def field(name, kind="FLOAT"):
        node = tree.nodes.new("GeometryNodeInputNamedAttribute")
        node.data_type = kind
        node.inputs["Name"].default_value = name
        return node.outputs["Attribute"]

    corrected = math(tree, "SUBTRACT", dist.outputs["Value"], field("lod_bias_m"))
    keep = math(tree, "LESS_THAN", field("lod_seed"), remap(tree, corrected, *REGIMENT_FADE, 1.0, 0.0))
    keep = math(tree, "MULTIPLY", keep, field("far_body"))
    # Cull the station once, before moving the shoulder and wrist points. Otherwise
    # the distance field can retain one hand while culling the other at the LOD edge.
    visible = tree.nodes.new("GeometryNodeSeparateGeometry")
    visible.domain = "POINT"
    set_input(tree, visible.inputs["Geometry"], source)
    set_input(tree, visible.inputs["Selection"], keep)
    source = visible.outputs["Selection"]
    directions = tree.nodes.new("ShaderNodeCombineXYZ")
    set_input(tree, directions.inputs["Z"], field("heading"))
    body = tree.nodes.new("GeometryNodeJoinGeometry")
    for asset in (template.body, template.helmet, template.shoulder_guards):
        asset.location.z = -14_000
        tree.links.new(_geo_object(tree, asset).outputs["Geometry"], body.inputs[0])
    instances = tree.nodes.new("GeometryNodeJoinGeometry")
    items = [(source, body.outputs[0], directions.outputs[0], (1., 1., 1.), False)]
    for (hand, _), arm, pennants in zip(SIGNAL_HANDS, template.arms, flags):
        choices = tree.nodes.new("GeometryNodeGeometryToInstance")
        for flag in pennants:
            flag.location.z = -14_000
            tree.links.new(_geo_object(tree, flag).outputs["Geometry"], choices.inputs["Geometry"])
        arm.object.location.z = -14_000
        sleeve = _geo_object(tree, arm.object).outputs["Geometry"]
        for geometry, origin, rotation, scale, pick in (
            (sleeve, "shoulder", "arm_euler", (1., 1., 1.), False),
            (choices.outputs["Instances"], "grip", "flag_euler", field(f"{hand}_flag_scale", "FLOAT_VECTOR"), True),
        ):
            pivot = tree.nodes.new("GeometryNodeSetPosition")
            set_input(tree, pivot.inputs["Geometry"], source)
            set_input(tree, pivot.inputs["Offset"], field(f"{hand}_{origin}", "FLOAT_VECTOR"))
            items.append((pivot.outputs[0], geometry, field(f"{hand}_{rotation}", "FLOAT_VECTOR"), scale, pick))
    phase_index = field("wind_phase", "INT")
    for stations, geometry, rotation, scale, pick in items:
        node = tree.nodes.new("GeometryNodeInstanceOnPoints")
        set_input(tree, node.inputs["Points"], stations)
        set_input(tree, node.inputs["Instance"], geometry)
        set_input(tree, node.inputs["Rotation"], rotation)
        set_input(tree, node.inputs["Scale"], scale)
        if pick:
            node.inputs["Pick Instance"].default_value = True
            set_input(tree, node.inputs["Instance Index"], phase_index)
        tree.links.new(node.outputs[0], instances.inputs[0])
    set_input(tree, output, instances.outputs[0])
    obj.modifiers.new("Wind-shaped linen keyed to the shared clock", "NODES").node_group = tree
    obj.cycles.use_deform_motion = False
    delays = wave_delay(points[:, 0], points[:, 1], jitter=True)
    print("Station counts", {name: len(group) for name, group in
                             zip(("display", "pits", "pyramid", "plain"), groups)}, flush=True)
    court = slice(len(display), len(display) + len(groups[1]))
    return (obj, (delays, yaw, rng.uniform(0, 2*np.pi, len(points))), dist.inputs[1],
            (court, circuit.court_addresses(points[court])))


def _flame_mesh(layer, palette):
    fire = MeshBuilder()
    for i, (x, y, z, w, h, angle) in enumerate(
        ((0, 0, 0.19, 0.17, 0.37, -0.37), (0.13, 0, 0.15, 0.095, 0.30, 0.46),
         (-0.13, 0.02, 0.11, 0.09, 0.25, -0.51), (0.02, -0.036, 0.095, 0.096, 0.19, 0.11))
    ):
        oval(fire, (0, 0, 0), (w, w * 0.83, h), int(i == 3), sides=7, levels=5,
             transform=T(x, y, z) @ R("y", angle))
    obj = fire.to_blender("Fire template", layer, palette)
    mesh = obj.data
    bpy.data.objects.remove(obj, do_unlink=True)
    return mesh


def display_hearth(layer, light_layer, fire, architecture):
    build_display_foreground().to_blender("Display Array / hewn terraces and brazier parapet", layer,
                                           [display_stone(), display_stone(mortar=True), *architecture])
    vessel = imported_structure("han_temple_cauldron.dae", DISPLAY_BRAZIER_HEIGHT, hero_brazier_material())
    pot = add_geometry(layer, "Display foreground / bronze cauldron", vessel, DISPLAY_BRAZIER)
    pot.rotation_euler.z = -.28
    bevel = pot.modifiers.new("Soft cast bronze edges", "BEVEL")
    bevel.width, bevel.segments = .008, 2
    fuel = build_display_hearth()
    coal = solid("Display hearth / charcoal", (.031, .020, .016), 0, .94, 42)
    ember = solid("Display hearth / hot coals", (1, .062, .009), rough=.85, emission=3.4)
    x, y, z = DISPLAY_BRAZIER
    bed = fuel.to_blender("Display foreground / ember bed", layer, [coal, ember, fire[0]])
    bed.location = (x, y, z)
    ignition = (x, y, z + .972)
    fire_material, clock = cauldron_volume(ignition, BLIZZARD_WIND)
    bounds = MeshBuilder()
    bounds.box((2.80, 1.65, 1.55), T(.47, .20, .48))
    plume = bounds.to_blender("Display foreground / wind-sheared fire and smoke", layer, [fire_material])
    plume.location = ignition
    plume.visible_shadow = False
    plume.cycles.use_motion_blur = False
    lamp = light(light_layer, "Display brazier / flickering golden bounce", "POINT",
                 (1, .43, .14), 225, (x, y, z + 1.13), .27)
    rim = light(light_layer, "Display / raking warm rim", "AREA", (1, .70, .37), 425, (-8.8, 9.8, 4.95))
    rim.data.shape, rim.data.size = "DISK", 3.6
    rim.rotation_euler = (Vector((-12.2, -.45, 2.78)) - rim.location).to_track_quat("-Z", "Y").to_euler()
    return plume, lamp, clock


def tower_hearth(layer, light_layer, flame_mesh, bronze):
    x, y, z = PYLONS[0]
    at = (x, y - 5.22, z - .01)
    vessel = imported_structure("han_temple_cauldron.dae", 1.34, bronze)
    add_geometry(layer, "Southwest signal tower / roof brazier", vessel, at)
    source = (at[0], at[1], at[2] + 1.15)
    flame = add_geometry(layer, "Southwest signal tower / flame", flame_mesh, source)
    lamp = light(light_layer, "Southwest signal tower / firelight", "POINT", (1, .31, .083), 145,
                 (source[0], source[1], source[2] + .27), .22)
    return flame, lamp


def pyramid(layer, light_layer, stone, structures, fire_mesh, guard):
    asset = build_pyramid()
    asset.masonry.to_blender("Carved CPU masonry and raised causeways", layer, stone)
    caches = {}
    for filename, point, height, heading, material in asset.imports:
        key = (filename, height, material)
        if key not in caches:
            caches[key] = imported_structure(filename, height, structures[material])
        obj = add_geometry(layer, filename.removesuffix(".dae"), caches[key], point)
        obj.rotation_euler.z = heading
    braziers = []
    for i, point in enumerate(asset.orbs):
        flame = add_geometry(layer, f"Imperial cauldron flame {i + 1}", fire_mesh, point)
        x, y, z = point
        lamp = light(light_layer, f"Imperial cauldron {i + 1}", "POINT", (1, .24, .058), 1500,
                     (x, y, z + 0.57), 1.45)
        braziers.append((flame, lamp))
    for side in (-1, 1):
        for index in range(7):
            for template in (guard.body, guard.helmet):
                obj = add_geometry(layer, "Summit guard", template.data,
                                   (side * (5 + index * 4.0), PYRAMID_CENTER[1] - 30.9, PYRAMID_TOP + .60))
                obj.rotation_euler.z = side * .30
    return braziers


def cavalry(layer, source_layer, light_layer, armor, helmet, poles, fire_materials, structures, frame_scale):
    horse_source = load_horse(source_layer)
    saddle = saddle_harness(poles, source_layer)
    saddle.location.z = -14_000
    rider = build_soldier("rider", armor[2], helmet, source_layer, "Mounted Han rider")
    for obj in (rider.body, rider.helmet):
        obj.location.z = -14_000
    cart = build_chariot(structures[0])
    torch = MeshBuilder()
    torch.tube((0, 0, -.58), (0, 0, .14), .026, 0, seg=8)
    oval(torch, (.01, 0, .19), (.082, .073, .155), 1, sides=9, levels=5)
    prop = torch.to_blender("Mounted signal torch source", source_layer, [poles[0], fire_materials[0]])
    prop.location.z = -14_000
    output = []
    phases = {}
    streamers = {}
    charge_red = solid("Courier pennants / cinnabar-dyed silk", (.29, .026, .018), 0., .71, 42)
    charge_hem = solid("Courier pennants / warm gold binding", (.40, .15, .035), .22, .68, 66)
    for index, courier in enumerate(cavalry_messengers(0)):
        root = bpy.data.objects.new(f"Courier {index + 1}", None)
        layer.objects.link(root)
        name = f"Courier {index + 1} / Horse.glb"
        phase = index % 6
        if phase in phases:
            sample = phases[phase]
            horse = add_geometry(layer, name, sample.data, parent=root)
            horse.rotation_mode = "XYZ"
            horse.location, horse.scale, horse.rotation_euler = sample.location, sample.scale, sample.rotation_euler
        else:
            horse = copy_horse(horse_source, layer, name, root, phase=phase * 5, frame_scale=frame_scale)
            phases[phase] = horse
        horse.cycles.use_deform_motion = True
        horse.cycles.motion_steps = 1
        add_geometry(layer, f"Courier {index + 1} saddle", saddle.data, parent=root)
        seat = (0, -.07, 1.38)
        crew = []
        for part in (rider.body, rider.helmet):
            obj = add_geometry(layer, f"Courier {index + 1} / {part.name}", part.data, seat, root)
            obj.rotation_euler.z = np.pi
            crew.append(obj)
        add_geometry(layer, f"Courier {index + 1} / signal torch", prop.data, (.29, .22, 2.26), root)
        if courier.chariot:
            add_geometry(layer, f"Courier {index + 1} / Han chariot", cart, (0, -2.24, -.04), root)
        name = f"Courier {index + 1} / streaming lance pennant"
        if phase not in streamers:
            pennant = build_charge_pennant(name, layer, (*poles, charge_red, charge_hem), phase * .73)
            streamers[phase] = pennant
            pennant.parent = root
        else:
            pennant = add_geometry(layer, name, streamers[phase].data, parent=root)
        pennant.location = (-.31, -.28, 1.13)
        pennant.cycles.use_deform_motion = True
        pennant.cycles.motion_steps = 1
        lamp = None
        if courier.leader:
            lamp = light(light_layer, f"Courier {index + 1} / bounce", "POINT", (1, .34, .085), 170, (0, 0, 0), .34)
            lamp.parent = root
            lamp.location = (.29, .22, 2.49)
        output.append((root, crew, lamp))
    return output, tuple(streamers.values())


SLATE_ROUTES = ((-10, 10, -242, -41), (-11, 11, 719, 4160),
                (-1510, -11, 1030, 1043), (11, 1510, 1030, 1043),
                (-1650, -11, 1640, 1655), (11, 1650, 1640, 1655))


def ground_assets(layer, palette, flame_palette, fire_mesh, signal, floorplan, outer_torches):
    ground = MeshBuilder()
    soil, floorplan_strength = ground_material(signal, floorplan)
    extent = 20_000
    bounds = [pit.bounds for pit in PITS]
    xs = sorted({-extent, extent, *(edge for x0, x1, _, _ in bounds for edge in (x0, x1))})
    ys = sorted({-extent, extent, *(edge for _, _, y0, y1 in bounds for edge in (y0, y1))})
    for x0, x1 in zip(xs, xs[1:]):
        for y0, y1 in zip(ys, ys[1:]):
            x, y = (x0 + x1) / 2, (y0 + y1) / 2
            if any(a < x < b and c < y < d for a, b, c, d in bounds):
                continue
            ground.add([(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)], [(0, 1, 2, 3)])
    terrain = ground.to_blender("40 km matte loess basin with nine excavated pits", layer, [soil])
    uvs = terrain.data.uv_layers.new(name="UVMap")
    for loop, uv in zip(terrain.data.loops, uvs.uv):
        coord = terrain.data.vertices[loop.vertex_index].co
        uv.vector = (coord.x * .17, coord.y * .17)

    beacons = []
    for i, (name, vertices, quads) in enumerate(eroded_basin_ranges()):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(vertices.tolist(), [], quads.tolist())
        mesh.polygons.foreach_set("use_smooth", np.ones(len(quads), dtype=np.bool_))
        mesh.materials.append(ridge_material((208, 367, 675)[i]))
        mesh.update()
        add_geometry(layer, name, mesh)
        if i == 0:
            crest = inner_ridge_walk(vertices, int(quads[0, 1]))
            wall, tower, placements = build_great_wall(crest)
            wall.to_blender("Great Wall / ridgeline ramparts", layer, palette)
            template = tower.to_blender("Great Wall / shared beacon masonry", layer, palette)
            mesh = template.data
            bpy.data.objects.remove(template, do_unlink=True)
            for k, (location, yaw) in enumerate(placements, start=1):
                add_geometry(layer, f"Great Wall / beacon tower {k:02}", mesh, location).rotation_euler.z = yaw
                x, y, z = location
                flame = add_geometry(layer, f"Great Wall / signal fire {k:02}", fire_mesh, (x, y, z + 94.0))
                flame.scale = (48., 48., 52.)
                beacons.append(flame)

    spine = MeshBuilder()
    for x0, x1, y0, y1 in SLATE_ROUTES:
        spine.add([(x0, y0, .038), (x1, y0, .038), (x1, y1, .038), (x0, y1, .038)], [(0, 1, 2, 3)])
    spine.to_blender("Slate paving on the central spine and its cross-axes", layer, [spine_paving()])

    fixtures, wicks = MeshBuilder(), MeshBuilder()
    points = [(side * (CAUSEWAY_WIDTH / 2 - .33), y, float(deck_height(y)))
              for y in np.arange(44, 454, 7.75) if all(abs(y - crossing) > 6.6 for crossing in CROSS_BUSES)
              for side in (-1, 1)]
    points.extend((x, y + side * 6.0, CAUSEWAY_DECK)
                  for y in CROSS_BUSES for x in np.arange(-326, 330, 11.6) if abs(x) > CAUSEWAY_WIDTH / 2 + .35
                  for side in (-1, 1))
    points.extend(outer_torches)
    avenue_torches = []
    for x0, x1, y0, y1 in SLATE_ROUTES:
        if x1 - x0 < y1 - y0:
            avenue_torches.extend((x, y, .04) for y in np.arange(y0 + 22, y1, 43) for x in (x0 + 1, x1 - 1))
        else:
            avenue_torches.extend((x, y, .04) for x in np.arange(x0 + 28, x1, 58) for y in (y0 + 1, y1 - 1))
    for locations, scale in ((points, 1.0), (avenue_torches, 1.8)):
        for x, y, z in locations:
            fixtures.cylinder(.105 * scale, .69 * scale, T(x, y, z + .345 * scale), 0, seg=7)
            fixtures.cylinder(.17 * scale, .13 * scale, T(x, y, z + .71 * scale), 1, seg=8)
            oval(wicks, (x, y, z + .86 * scale), (.095 * scale, .095 * scale, .14 * scale),
                 0, sides=7, levels=5)
    fixtures.to_blender("Bronze lamps along the elevated causeways", layer, [palette[3], palette[4]])
    wicks.to_blender("Amber causeway embers", layer, flame_palette)
    return floorplan_strength, beacons


def basin_relief(layer, stone, structures):
    relief = build_basin_relief()
    templates = {}
    for name, builder in relief.modules.items():
        source = builder.to_blender(name, layer, stone)
        templates[name] = source.data
        bpy.data.objects.remove(source, do_unlink=True)
    for name, position, heading in relief.placements:
        obj = add_geometry(layer, f"Basin / {name}", templates[name], position)
        obj.rotation_euler.z = heading
    caches = {}
    for name, position, height, heading, material in relief.imports:
        key = name, height, material
        if key not in caches:
            caches[key] = imported_structure(name, height, structures[material])
        obj = add_geometry(layer, f"Basin / {name.removesuffix('.dae')}", caches[key], position)
        obj.rotation_euler.z = heading
    return relief.torches, relief.clearances


def die_instances(layer, templates, circuit, floorplan, stone, flame, clearances):
    placements = circuit.relief_placements((*clearances, *SLATE_ROUTES))
    materials = (stone, die_plinth_material(floorplan), die_slate_material(floorplan), flame)
    tree = bpy.data.node_groups.new("V8 / Stone die instances", "GeometryNodeTree")
    tree.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    tree.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    prototype = tree.interface.new_socket(name="Prototype", in_out="INPUT", socket_type="NodeSocketObject")
    reveal = tree.interface.new_socket(name="Relief", in_out="INPUT", socket_type="NodeSocketFloat")
    reveal.default_value = 1.
    source = tree.nodes.new("NodeGroupInput").outputs
    output = tree.nodes.new("NodeGroupOutput").inputs

    asset = tree.nodes.new("GeometryNodeObjectInfo")
    asset.transform_space = "ORIGINAL"
    set_input(tree, asset.inputs["Object"], source["Prototype"])
    dimensions = tree.nodes.new("GeometryNodeInputNamedAttribute")
    dimensions.data_type = "FLOAT_VECTOR"
    dimensions.inputs["Name"].default_value = "dimensions"
    heading = tree.nodes.new("GeometryNodeInputNamedAttribute")
    heading.data_type = "FLOAT"
    heading.inputs["Name"].default_value = "heading"
    direction = tree.nodes.new("ShaderNodeCombineXYZ")
    set_input(tree, direction.inputs["Z"], heading.outputs["Attribute"])
    riser = tree.nodes.new("ShaderNodeCombineXYZ")
    riser.inputs["X"].default_value = riser.inputs["Y"].default_value = 1
    set_input(tree, riser.inputs["Z"], source["Relief"])
    scale = tree.nodes.new("ShaderNodeVectorMath")
    scale.operation = "MULTIPLY"
    set_input(tree, scale.inputs[0], dimensions.outputs["Attribute"])
    set_input(tree, scale.inputs[1], riser.outputs[0])
    instances = tree.nodes.new("GeometryNodeInstanceOnPoints")
    set_input(tree, instances.inputs["Points"], source["Geometry"])
    set_input(tree, instances.inputs["Selection"], math(tree, "GREATER_THAN", source["Relief"], 0))
    set_input(tree, instances.inputs["Instance"], asset.outputs["Geometry"])
    set_input(tree, instances.inputs["Rotation"], direction.outputs[0])
    set_input(tree, instances.inputs["Scale"], scale.outputs["Vector"])
    set_input(tree, output["Geometry"], instances.outputs["Instances"])

    modifiers, counts = [], {}
    for name, builder in build_die_modules().items():
        points = placements[name]
        source_obj = builder.to_blender(f"Die prototype / {name}", templates, materials)
        source_obj.location.z = -14_000
        mesh = bpy.data.meshes.new(f"Die points / {name}")
        mesh.vertices.add(len(points))
        locations = np.zeros((len(points), 3), dtype=np.float32)
        locations[:, :2] = points[:, :2]
        mesh.vertices.foreach_set("co", locations.ravel())
        for field, kind, prop, values in (("dimensions", "FLOAT_VECTOR", "vector", points[:, 2:5]),
                                          ("heading", "FLOAT", "value", points[:, 5])):
            attr = mesh.attributes.new(field, kind, "POINT")
            attr.data.foreach_set(prop, np.ascontiguousarray(values).ravel())
        mesh.update()
        emitter = add_geometry(layer, f"Die array / {name}", mesh)
        emitter.cycles.use_motion_blur = False
        mod = emitter.modifiers.new("Atlas placements / shared stone mesh", "NODES")
        mod.node_group = tree
        getattr(mod.properties.inputs, prototype.identifier).value = source_obj
        getattr(mod.properties.inputs, reveal.identifier).value = 1.
        modifiers.append(mod)
        counts[name] = len(points)
    print(f"VLSI stone die: {sum(counts.values()):,} instances. {counts}", flush=True)
    return modifiers, reveal.identifier, counts


def shadow_stencil(layer):
    # The sun's projection is corrected in the material so the noise tracks the basin.
    mat, uniforms = cloud_gobo(SUNS[0])
    mesh = MeshBuilder()
    extent, height = 14_000, 320
    mesh.add([(-extent, -extent, height), (extent, -extent, height), (extent, extent, height),
              (-extent, extent, height)], [(0, 1, 2, 3)])
    stencil = mesh.to_blender("Cloud shadow stencil / shadow rays only", layer, [mat])
    for ray in ("camera", "diffuse", "glossy", "transmission", "volume_scatter"):
        setattr(stencil, f"visible_{ray}", False)
    return uniforms


def basin_dust(layer):
    gate_x, gate_y = np.asarray(HERO_GATE).mean(axis=0)
    gate = (gate_x, gate_y, display_height(gate_x) + 1.4)
    domains = (
        ("A / Basin and towers drifting loess", (6800, 6400, 145), (0, 260, 67.5),
         .00105, (.0034, .0050, .036), (.58, -.24, .042)),
        ("B / Horizon sandstorm curtain", (10500, 3800, 300), (0, 3100, 145.0),
         .00046, (.0019, .0032, .017), (.72, -.18, .026)),
    )
    clocks = []
    for name, size, origin, density, frequency, speed in domains:
        material, clock = drifting_dust(name, density, frequency, tuple(3 * rate for rate in speed), gate)
        shell = MeshBuilder()
        shell.box(size)
        obj = shell.to_blender(name, layer, [material])
        obj.location = origin
        obj.visible_shadow = False
        clocks.append(clock)
    return clocks


def smooth01(value):
    t = np.clip(value, 0., 1.)
    return t * t * (3. - 2. * t)


def storm_lightning(layer, lights, ridge):
    """Stage three cloud-to-ground return strokes with coaxial corona."""
    cues = ((-.46, 3300., 1800.), (.32, 3000., 1710.), (-.46, 3100., 1610.))
    bolts = []
    for index, (frame, (screen_x, distance, cloud_base)) in enumerate(zip(LIGHTNING_FRAMES, cues), start=1):
        camera, projection = camera_pose(frame).matrices()
        right, heading = camera[:2, 0], -camera[:2, 2]
        heading /= np.linalg.norm(heading)
        origin = camera[:3, 3]
        xy = origin[:2] + distance * (heading + screen_x / projection[0, 0] * right)
        hit, terrain, _, _ = ridge.ray_cast((*xy, 1900.), (0., 0., -1.))
        contact = np.array((*xy, max(0., terrain.z) if hit else 0.))
        rng = np.random.default_rng(SEED + 310 * index)
        cloud = np.array((*xy, cloud_base))
        cloud[:2] += rng.uniform(-64., 64., 2)
        tree = generate_bolt_tree(cloud, contact, rng, jitter=64., fork_from=.43, branch_prob=.38)
        mesh = MeshBuilder()
        for generation, channels in enumerate(tree):
            radius, tip = ((1.05, .50), (.46, .24), (.22, .10))[generation]
            for path in channels:
                mesh.add(*tube_geometry(path, radius, tip), 2 if generation == 2 else 0)
                if generation != 2:
                    mesh.add(*tube_geometry(path, 5.5 * radius, 5.5 * tip, 10), 1)
        palette, brightness = lightning_plasma()
        bolt = mesh.to_blender(f"Monsoon lightning / mid_sky / f{frame}", layer, palette)
        bolt.data.polygons.foreach_set("use_smooth", [p.material_index == 1 for p in bolt.data.polygons])
        bolt["arc_segments"] = [sum(len(path) - 1 for path in channels) for channels in tree]
        bolt["cloud_origin"], bolt["terrain_contact"] = cloud.tolist(), contact.tolist()
        bolt.hide_render, bolt.visible_shadow = True, False
        bolt.cycles.use_motion_blur = False
        path = tree[0][0]
        upper = path[np.argmin(abs(path[:, 2] - 975.))]
        source = light(lights, f"Lightning {index} / thundercloud", "POINT", (.59, .75, 1.), 0., upper, 210.)
        impact = light(lights, f"Lightning {index} / ground impact", "POINT", (.70, .84, 1.), 0.,
                       contact + (0., 0., 24.), 54.)
        bolts.append((bolt, brightness, source, impact))
    return bolts


class RainStreaks:
    """Two camera-centered curtains sampled from world-space falling rain."""

    curtains = ((5200, (-8.6, -6.4, .8), (8.6, 6.4, 21.4)),
                (3800, (-26., -19., 24.), (26., 19., 56.)))
    count = sum(curtain[0] for curtain in curtains)
    squall_wind = (-11.5, -4.5, -24.5)
    # Crosswind bias keeps the slant readable from the fixed orbit camera.
    velocity = np.array((-9.1, 4.9, -24.5))

    def __init__(self, layer, templates):
        rng = np.random.default_rng(SEED + 729)
        # Freeze the sampling basis through the storm so camera rotation adds no drop motion.
        self.basis = camera_pose(720).matrices()[0][:3, :3] @ np.diag((1., 1., -1.))
        self.local_velocity = self.velocity @ self.basis
        self.fall = self.local_velocity / np.linalg.norm(self.local_velocity)
        self.lower = np.repeat([lower for _, lower, _ in self.curtains], [n for n, _, _ in self.curtains], axis=0)
        self.upper = np.repeat([upper for _, _, upper in self.curtains], [n for n, _, _ in self.curtains], axis=0)
        self.span = self.upper - self.lower
        self.start = rng.uniform(self.lower, self.upper)
        radii = rng.uniform(.004, .0085, self.count)
        self.drop_seed = rng.random(self.count)
        self.sizes = np.column_stack((radii, radii, rng.uniform(.72, 1.24, self.count)))
        self.positions = np.zeros((self.count, 3), dtype=np.float32)
        self.scales = np.zeros_like(self.positions)
        self.active = False

        builder = MeshBuilder()
        vertices, faces, uv = rain_spindle()
        builder.add(vertices, faces)
        material, self.flash = rain_water()
        drop = builder.to_blender("Rain streak prototype", templates, [material])
        drop.data.uv_layers.new(name="Tail-to-head").uv.foreach_set(
            "vector", np.ascontiguousarray(uv[[loop.vertex_index for loop in drop.data.loops]]).ravel())
        drop.data.polygons.foreach_set("use_smooth", [True] * len(drop.data.polygons))
        drop.location.z = -14_000
        mesh = bpy.data.meshes.new("Monsoon drop IDs")
        mesh.vertices.add(self.count)
        mesh.attributes.new("rain_scale", "FLOAT_VECTOR", "POINT")
        mesh.attributes.new("rain_fall", "FLOAT_VECTOR", "POINT")
        mesh.attributes.new("id", "INT", "POINT").data.foreach_set("value", np.arange(self.count, dtype=np.int32))
        self.object = add_geometry(layer, "Monsoon / falling rain", mesh)
        self.object.visible_shadow = False
        self.object.cycles.use_deform_motion = False
        self.object.cycles.motion_steps = 1

        tree = bpy.data.node_groups.new("Monsoon / instanced rain streaks", "GeometryNodeTree")
        for direction in ("INPUT", "OUTPUT"):
            tree.interface.new_socket(name="Geometry", in_out=direction, socket_type="NodeSocketGeometry")
        scales = tree.nodes.new("GeometryNodeInputNamedAttribute")
        scales.data_type = "FLOAT_VECTOR"
        scales.inputs["Name"].default_value = "rain_scale"
        length = tree.nodes.new("ShaderNodeSeparateXYZ")
        set_input(tree, length.inputs[0], scales.outputs["Attribute"])
        streaks = tree.nodes.new("GeometryNodeInstanceOnPoints")
        set_input(tree, streaks.inputs["Points"], tree.nodes.new("NodeGroupInput").outputs["Geometry"])
        set_input(tree, streaks.inputs["Selection"], length.outputs["Z"])
        set_input(tree, streaks.inputs["Instance"], _geo_object(tree, drop).outputs["Geometry"])
        fall = tree.nodes.new("GeometryNodeInputNamedAttribute")
        fall.data_type = "FLOAT_VECTOR"
        fall.inputs["Name"].default_value = "rain_fall"
        angle = tree.nodes.new("FunctionNodeAlignRotationToVector")
        angle.axis = "Z"
        set_input(tree, angle.inputs["Vector"], fall.outputs["Attribute"])
        set_input(tree, streaks.inputs["Rotation"], angle.outputs["Rotation"])
        set_input(tree, streaks.inputs["Scale"], scales.outputs["Attribute"])
        set_input(tree, tree.nodes.new("NodeGroupOutput").inputs["Geometry"], streaks.outputs["Instances"])
        self.object.modifiers.new("World-space rain on stable points", "NODES").node_group = tree

    def move(self, frame, camera_pos, storm):
        if storm <= 0 and not self.active:
            return
        self.active = storm > 0
        if self.active:
            time = frame / FPS
            offset = self.start + time * self.local_velocity - np.asarray(camera_pos) @ self.basis
            relative = self.lower + (offset - self.lower) % self.span
            world = relative @ self.basis.T + camera_pos
            gust = rain_squall(world, time, self.squall_wind)
            fall_progress = 1. - (relative[:, 1] - self.lower[:, 1]) / self.span[:, 1]
            bend = (fall_progress**2 - .25) * (.33 + .41 * self.drop_seed) * gust
            relative[:, 0] += bend
            self.positions[:] = relative @ self.basis.T + camera_pos
            edge = np.minimum(relative - self.lower, self.upper - relative)
            near = slice(0, self.curtains[0][0])
            edge[near, 2] = (self.upper - relative)[near, 2]
            fade = smooth01((edge.min(axis=1) - .45) / 1.8)
            fade[near] *= smooth01((relative[near, 2] - self.lower[near, 2]) / .65)
            half = self.sizes[:, 2] / 2
            along = np.clip(relative @ self.fall, -half, half)
            closest = np.linalg.norm(relative - along[:, None] * self.fall, axis=1) - self.sizes[:, 0]
            clear = smooth01((closest - .35) / .20)
            self.scales[:] = self.sizes * (storm * clear * fade * (.53 + .47 * gust))[:, None]
            vectors = self.velocity + ((gust - .7) * 1.15)[:, None] * self.basis[:, 0]
            self.scales[:, 2] *= np.linalg.norm(vectors, axis=1) / np.linalg.norm(self.velocity)
            self.object.data.attributes["rain_fall"].data.foreach_set(
                "vector", np.ascontiguousarray(vectors, dtype=np.float32).ravel())
        else:
            self.scales.fill(0)
        mesh = self.object.data
        mesh.vertices.foreach_set("co", self.positions.ravel())
        mesh.attributes["rain_scale"].data.foreach_set("vector", self.scales.ravel())
        mesh.update()


class AirborneParticles:
    """Stable point IDs and continuous trajectories for the Cycles shutter samples."""

    def __init__(self, layer, templates, display_fire, tower_fire, braziers):
        rng = np.random.default_rng(SEED + 410)
        fields = (
            (5000, (-19, -42, .30), (6, 36, 11.), (.020, .042), (4.5, 8.)),
            (24000, (-34, -46, .30), (18, 60, 18.), (.013, .026), (10.5, 16.5)),
            (5000, (-17, -39, 1.12), (-4, 31, 2.27), (.010, .020), (14., 21.)),
            (2500, (-145, 80, 2.00), (55, 320, 68.0), (.020, .056), (13.5, 21.)),
            (800, (-250, 360, 55), (-90, 520, 130), (.022, .060), (13.5, 21.)),
        )
        self.dust = np.concatenate([rng.uniform(lo, hi, (count, 3)) for count, lo, hi, _, _ in fields])
        self.grain = np.concatenate([rng.uniform(*size, count) for count, _, _, size, _ in fields])
        self.readable_snow = slice(0, fields[0][0])
        self.gale_snow = slice(fields[0][0], fields[0][0] + fields[1][0])
        self.gust = rng.uniform(0, 2 * np.pi, self.dust.shape)
        self.wind = rng.uniform((.75, .45, .28), (2.40, 1.55, .85), self.dust.shape)
        # Continuous wrap-safe gale trajectories for fierce diagonal blizzard & sandstorm streaks.
        dcount = len(self.dust)
        self.gale_period = rng.uniform(1.15, 2.35, dcount)
        self.gale_phase = rng.random(dcount)
        speeds = np.concatenate([rng.uniform(*speed, count) for count, _, _, _, speed in fields])
        direction = np.array(BLIZZARD_WIND) / np.linalg.norm(BLIZZARD_WIND)
        self.gale_vel = speeds[:, None] * direction
        self.spindrift = slice(self.gale_snow.stop, self.gale_snow.stop + fields[2][0])
        self.gale_vel[self.spindrift, :2] *= 1.23
        self.gale_vel[self.spindrift, 2] *= .09
        motion = np.random.default_rng(SEED + 411)
        self.flake_seed = motion.random(dcount)
        self.flutter_amplitude = self.wind[:, 0] * .20
        self.flutter_amplitude[self.readable_snow] *= 1.7
        self.flutter_amplitude[self.spindrift] *= .27
        self.rotation_seed = motion.uniform(-np.pi, np.pi, (dcount, 3))
        self.rotation_speed = motion.uniform(-2.5, 2.5, (dcount, 3))

        sources = [(display_fire.location, 128, .0105, 2.3), (tower_fire.location, 96, .022, 2.8)]
        sources.extend((flame.location, 48, .051, 5.7) for flame, _ in braziers)
        for i, y in enumerate(np.arange(44, 454, 7.75)[8:20]):
            if any(abs(y - crossing) <= 6.6 for crossing in CROSS_BUSES):
                continue
            x = (-1)**i * (CAUSEWAY_WIDTH / 2 - .33)
            sources.append(((x, y, float(deck_height(y)) + .9), 14, .021, 2.6))
        for i, x in enumerate(np.arange(-326, 330, 11.6)[20:34]):
            if abs(x) <= CAUSEWAY_WIDTH / 2 + .35:
                continue
            y = CROSS_BUSES[0] + (-1)**i * 6.0
            sources.append(((x, y, CAUSEWAY_DECK + .89), 16, .021, 2.8))
        self.ignition = np.repeat(np.asarray([tuple(p) for p, _, _, _ in sources]),
                                  [n for _, n, _, _ in sources], axis=0)
        sizes = np.repeat([r for _, _, r, _ in sources], [n for _, n, _, _ in sources])
        reach = np.repeat([h for _, _, _, h in sources], [n for _, n, _, _ in sources])
        ember_count = len(self.ignition)
        self.ignition[:, :2] += rng.uniform(-.16, .16, (ember_count, 2))
        self.ember_size = sizes * rng.uniform(.40, 1.30, ember_count)
        self.flight = rng.uniform(34, 85, ember_count)
        self.offset = rng.random(ember_count)
        self.tumble = rng.uniform(0, 2 * np.pi, ember_count)
        self.ember_wind = np.column_stack((reach * rng.uniform(.22, .68, ember_count),
                                         reach * rng.uniform(-.38, .12, ember_count),
                                         reach * rng.uniform(.49, 1, ember_count)))
        self.hearth = slice(0, sources[0][1])
        count = sources[0][1]
        self.ember_size[self.hearth] = rng.uniform(.003, .009, count)
        self.flight[self.hearth] = rng.uniform(7, 17, count)
        travel = self.flight[self.hearth] / FPS * rng.uniform(9., 17., count)
        self.ember_wind[self.hearth, :2] = travel[:, None] * BLIZZARD_WIND[:2]
        self.ember_wind[self.hearth, 2] = rng.uniform(.31, .77, count)
        courier_count = len(cavalry_messengers(0))
        self.sparks_per_courier = 7
        self.spark_phase = rng.random((courier_count, self.sparks_per_courier))
        self.spark_radius = rng.uniform(.006, .021, self.spark_phase.shape)
        self.counts = {"airborne_dust": len(self.dust), "embers": ember_count, "courier_sparks": self.spark_phase.size}
        self.count = sum(self.counts.values())
        self.positions = np.empty((self.count, 3), dtype=np.float32)
        self.scales = np.empty_like(self.positions)

        mesh = bpy.data.meshes.new("Airborne particles / stable point IDs")
        mesh.vertices.add(self.count)
        mesh.attributes.new("radius_xyz", "FLOAT_VECTOR", "POINT")
        mesh.attributes.new("flake_rotation", "FLOAT_VECTOR", "POINT")
        group = mesh.attributes.new("is_ember", "BOOLEAN", "POINT")
        group.data.foreach_set("value", np.arange(self.count) >= len(self.dust))
        ids = mesh.attributes.new("id", "INT", "POINT")
        ids.data.foreach_set("value", np.arange(self.count, dtype=np.int32))
        self.object = add_geometry(layer, "Airborne dust and brazier embers", mesh)
        self.object.visible_shadow = False
        self.object.cycles.use_deform_motion = False
        self.object.cycles.motion_steps = 1
        tree = bpy.data.node_groups.new("Airborne particles / shared mineral and spark meshes", "GeometryNodeTree")
        for io in ("INPUT", "OUTPUT"):
            tree.interface.new_socket(name="Geometry", in_out=io, socket_type="NodeSocketGeometry")
        points = tree.nodes.new("NodeGroupInput").outputs["Geometry"]
        output = tree.nodes.new("NodeGroupOutput").inputs["Geometry"]
        scale = tree.nodes.new("GeometryNodeInputNamedAttribute")
        scale.data_type = "FLOAT_VECTOR"
        scale.inputs["Name"].default_value = "radius_xyz"
        kind = tree.nodes.new("GeometryNodeInputNamedAttribute")
        kind.data_type = "BOOLEAN"
        kind.inputs["Name"].default_value = "is_ember"
        invert = tree.nodes.new("FunctionNodeBooleanMath")
        invert.operation = "NOT"
        set_input(tree, invert.inputs[0], kind.outputs["Attribute"])
        combined = tree.nodes.new("GeometryNodeJoinGeometry")
        rotation = tree.nodes.new("GeometryNodeInputNamedAttribute")
        rotation.data_type = "FLOAT_VECTOR"
        rotation.inputs["Name"].default_value = "flake_rotation"
        for tag, ember, selection in (("Feathered snow crystal", False, invert.outputs[0]),
                                       ("Brazier spark", True, kind.outputs["Attribute"])):
            source = MeshBuilder()
            if ember:
                source.add([(1, 0, 0), (-.78, .14, 0), (-.18, .84, 0),
                            (-.12, -.69, 0), (.12, -.08, .75), (.04, .12, -.50)],
                           [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4),
                            (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)])
            else:
                angles = np.arange(12) * np.pi / 6
                edge = 1. - .18 * (np.arange(12) % 2)
                rings = np.column_stack((np.cos(angles) * edge, np.sin(angles) * edge,
                                         .14 * np.sin(angles * 3. + .7)))
                source.add(np.vstack(((.06, -.08, .28), rings)),
                           [(0, i + 1, (i + 1) % 12 + 1) for i in range(12)])
            material = airborne_mote(ember=ember)
            asset = source.to_blender(tag, templates, [material])
            if not ember:
                self.frost = material.node_tree.nodes["Winter flurries"].outputs[0]
                uv = asset.data.uv_layers.new(name="Feathered crystal")
                xy = np.array([asset.data.vertices[loop.vertex_index].co[:2] for loop in asset.data.loops])
                uv.uv.foreach_set("vector", np.ascontiguousarray(xy * .5 + .5, dtype=np.float32).ravel())
                asset.data.polygons.foreach_set("use_smooth", [True] * len(asset.data.polygons))
            asset.location.z = -14_000
            node = tree.nodes.new("GeometryNodeInstanceOnPoints")
            set_input(tree, node.inputs["Points"], points)
            set_input(tree, node.inputs["Selection"], selection)
            set_input(tree, node.inputs["Instance"], _geo_object(tree, asset).outputs["Geometry"])
            set_input(tree, node.inputs["Scale"], scale.outputs["Attribute"])
            attitude = (0., .16, atan2(BLIZZARD_WIND[1], BLIZZARD_WIND[0])) if ember else rotation.outputs["Attribute"]
            set_input(tree, node.inputs["Rotation"], attitude)
            tree.links.new(node.outputs["Instances"], combined.inputs[0])
        set_input(tree, output, combined.outputs[0])
        self.object.modifiers.new("Motes and sparks on stable points", "NODES").node_group = tree

    def move(self, frame, camera_pos):
        count = len(self.dust)
        t = frame / FPS
        # Continuous wrap-safe diagonal blizzard/gale motion with smooth end-of-cycle fade.
        gale_age = (t / self.gale_period + self.gale_phase) % 1.0
        gale_env = smooth01(gale_age / .08) * (1.0 - smooth01((gale_age - .84) / .14))
        flutter = snow_flutter(t, self.flake_seed, self.gust[:, 0], self.flutter_amplitude)
        flutter[self.spindrift, 2] *= .12
        drift = (gale_age - .5) * self.gale_period + .12 * gale_age**2
        self.positions[:count] = self.dust + drift[:, None] * self.gale_vel + flutter
        winter = 1.0 - smooth01((frame - 220.0) / 110.0)
        gale_r = self.grain * gale_env
        gale_r[self.spindrift] *= winter
        self.scales[:count] = gale_r[:, None]
        euler = np.zeros_like(self.positions)
        euler[:count] = self.rotation_seed + t * self.rotation_speed + .23 * np.sin(t * 1.7 + self.rotation_seed)
        self.object.data.attributes["flake_rotation"].data.foreach_set("vector", euler.ravel())
        age = (frame / self.flight + self.offset) % 1.
        # The dormant part of each cycle returns the point while the spark has no size.
        rise = smooth01(age / .82) * (1 - smooth01((age - .84) / .13))
        curl = .14 * rise * np.sin(self.tumble + 5 * rise)
        end = count + len(self.ignition)
        self.positions[count:end] = self.ignition + rise[:, None] * self.ember_wind
        self.positions[count:end, :2] += curl[:, None] * (-BLIZZARD_WIND[1], BLIZZARD_WIND[0])
        self.positions[count:end, 2] += .08 * rise * np.sin(self.tumble + 9 * rise)
        envelope = smooth01(age / .085) * (1 - smooth01((age - .59) / .22))
        envelope[self.hearth] *= 1 - smooth01((age[self.hearth] - .42) / .27)
        radius = self.ember_size * envelope
        self.scales[count:end] = radius[:, None] * (2.65, .56, .71)
        riders = cavalry_messengers(frame)
        xy = np.array([(r.x, r.y) for r in riders])
        velocity = np.array([r.velocity for r in riders])
        direction = velocity / np.linalg.norm(velocity, axis=1, keepdims=True)
        lateral = direction[:, ::-1] * (1, -1)
        elevation = np.array([deck_height(r.y) if r.direction == "main" else CAUSEWAY_DECK for r in riders])
        age = (frame / 19. + self.spark_phase) % 1.
        distance = smooth01(age / .84) * (1 - smooth01((age - .86) / .13))
        trail_xy = (xy + .29 * lateral)[:, None, :] + direction[:, None, :] * (.22 - 8.6 * distance[..., None])
        trail_xy += (0.65, -.29) * distance[..., None]
        spark_z = elevation[:, None] + 2.45 + .82 * distance
        self.positions[end:] = np.dstack((trail_xy, spark_z)).reshape(-1, 3)
        ember_fade = smooth01(age / .10) * (1 - smooth01((age - .60) / .24))
        live = np.array([r.visibility for r in riders])[:, None]
        sparks = (self.spark_radius * ember_fade * live).ravel()
        self.scales[end:] = sparks[:, None] * (2.30, .58, .68)
        camera_distance = np.linalg.norm(self.positions - camera_pos, axis=1)
        lens_fade = smooth01((camera_distance - 1.8) / .64)
        snow = slice(None, self.spindrift.stop)
        lens_fade[snow] = smooth01((camera_distance[snow] - .35) / .20)
        self.scales *= lens_fade[:, None]
        mesh = self.object.data
        mesh.vertices.foreach_set("co", self.positions.ravel())
        mesh.attributes["radius_xyz"].data.foreach_set("vector", self.scales.ravel())
        mesh.update()


def courier_puffs(layer, courier_count):
    card = MeshBuilder()
    card.add(((-.5, -.5, 0), (.5, -.5, 0), (.5, .5, 0), (-.5, .5, 0)), [(0, 1, 2, 3)])
    template = card.to_blender("Hoof dust template", layer, [hoof_dust()])
    mesh = template.data
    mesh.uv_layers.new(name="Puff UV").uv.foreach_set("vector", (0, 0, 1, 0, 1, 1, 0, 1))
    bpy.data.objects.remove(template, do_unlink=True)
    trails = []
    for courier in range(courier_count):
        puffs = []
        for i in range(6):
            puff = add_geometry(layer, f"Courier {courier + 1} / hoof dust {i + 1}", mesh)
            puff.visible_shadow = False
            puff.cycles.use_deform_motion = False
            puff.rotation_mode = "QUATERNION"
            puffs.append(puff)
        trails.append(puffs)
    return trails


def move_courier_puffs(trails, frame, camera, gale):
    view = Vector(camera)
    for i in range(len(trails[0])):
        for phase in range(3):
            age = ((frame + i * 3.0 + phase * 2.2) % 18.) / 18.
            past = cavalry_messengers(frame - age * 18.)
            envelope = smooth01(age / .16) * (1 - smooth01((age - .26) / .68))
            for j in range(phase, len(trails), 3):
                courier = past[j]
                dx, dy = courier.velocity
                speed = np.hypot(dx, dy)
                z = deck_height(courier.y) if courier.direction == "main" else CAUSEWAY_DECK
                wake = 2.4 if courier.chariot else 1.25
                x = courier.x - wake * dx / speed + (1.15 + .42 * gale) * age
                y = courier.y - wake * dy / speed - (.65 + .18 * gale) * age
                distance = np.linalg.norm(np.subtract((x, y, z), camera))
                puff = trails[j][i]
                center = Vector((x, y, z + .08 + .32 * age**.73))
                puff.location = center
                spin = (-1)**j * (.105 + .20 * age)
                puff.rotation_quaternion = (view - center).to_track_quat("Z", "Y") @ Quaternion((0, 0, 1), spin)
                spread = 1.15 if courier.chariot else .92
                puff.scale = (spread * (.52 + (1.15 + .35 * gale) * age),
                              spread * (.26 + (.55 + .22 * gale) * age), 1.)
                opacity = envelope * courier.visibility * (.28 + .14 * gale)
                puff.color = (1., 1., 1., opacity * (1 - smooth01((distance - 185) / 310)))


class Production:
    def __init__(self, args):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.scene = scene = bpy.context.scene
        self.device = configure_cycles(scene, args.device, args.samples, args.noise_threshold)
        scene.render.resolution_x, scene.render.resolution_y = args.res
        scene.render.resolution_percentage = 100
        self.fps = scene.render.fps = getattr(args, "fps", FPS)
        self.frame_scale = self.fps / FPS
        scene.render.use_motion_blur = not getattr(args, "no_motion_blur", False)
        scene.render.motion_blur_shutter = SHUTTER
        scene.render.motion_blur_position = "CENTER"
        scene.render.use_lock_interface = True
        scene.frame_start, scene.frame_end = 0, FRAME_COUNT * self.fps // FPS - 1
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGB"
        scene.render.image_settings.color_depth = "8"
        scene.render.use_file_extension = True
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast"
        scene.view_settings.exposure = 0.16
        (self.sky, self.sky_fill, self.sky_tint, self.sky_transitions, self.sky_sweep,
         self.sky_exposure) = world_setup(scene, args)
        self.circuit = Circuit()
        self.signals = float_image("V5.3 stage signals / courts and terraces", ATLAS_SIZE, alpha=True)
        self.floorplan = float_image("V6 1024² die / R clock G relief or pulse B module A ranks",
                                     (VLSI_SIZE, VLSI_SIZE), alpha=True)
        first_frame = args.frames[0] / self.frame_scale
        upload(self.signals, self.circuit.stage_map(first_frame))
        upload(self.floorplan, self.circuit.update_floorplan(first_frame))
        environment = collection(scene, "01 / Loess, horizon and dust")
        lights = collection(scene, "02 / Sunrise and local lantern fixtures")
        court = collection(scene, "03 / Display Array hero gate")
        formations = collection(scene, "04 / CPU and logic formations")
        templates = collection(scene, "05 / Imported mesh and animated sources")
        platform = collection(scene, "06 / CPU Pyramid and excavated core")
        horsemen = collection(scene, "07 / Elevated bus couriers")
        self.key_sun = sun_setup(lights)
        camera = bpy.data.cameras.new("36 mm cinematic camera")
        camera.sensor_width = SENSOR_WIDTH
        camera.sensor_fit = "HORIZONTAL"
        camera.clip_start, camera.clip_end = CLIP_START, CLIP_END
        camera.dof.use_dof = True
        camera.dof.aperture_blades = 9
        self.camera = bpy.data.objects.new("Continuous 48-second flight", camera)
        scene.collection.objects.link(self.camera)
        scene.camera = self.camera
        armor, helmet, poles, stone, structures, fire, rank_fabrics = asset_palettes(self.signals)
        self.fabrics = tuple((flag_cloth(white, detail=True), flag_cloth(white, hem=True, detail=True))
                             for white in (False, True))
        soldier = build_soldier("trooper", armor[1], helmet, templates, "Rank infantry source", signaling=True)
        self.rank_arms = soldier.arms
        rank_variants = tuple(
            tuple(build_flag(f"Rank flag / {name} {i + 1:02d}", templates, (*poles, *fabric),
                             phase=2 * np.pi * i / RANK_WIND_PHASES) for i in range(RANK_WIND_PHASES))
            for name, fabric in zip(("left ink", "right ivory"), rank_fabrics)
        )
        self.rank_flags = tuple(flag for variants in rank_variants for flag in variants)
        display = display_stations()
        x, y = display[:, :2].T
        self.close_indices = np.flatnonzero(((x > -13) & (-4.5 < y) & (y < 8)) |
                                            ((-16 < x) & (x < -14) & (-2.5 < y) & (y < 2)))
        self.regiment, self.station_phase, self.rank_view, self.court_clock = regiment(
            formations, self.circuit, soldier, rank_variants, display, self.close_indices,
        )
        self.close_signals = close_soldiers(court, armor, helmet, poles, self.fabrics,
                                           display, self.close_indices, self.station_phase[1])
        self.standard = build_flag("Display parapet / ivory wind standard", court,
                                   (*poles, *self.fabrics[1], bpy.data.materials["Close flag lashings / hemp"]),
                                   detail=True, phase=2.11)
        self.standard.location = (-7.46, 3.17, 1.626)
        for flag in (*self.rank_flags, *(flag for _, flags in self.close_signals for flag in flags), self.standard):
            flag.cycles.use_deform_motion = True
            flag.cycles.motion_steps = 1
        self.display_fire = display_hearth(court, lights, fire, stone[3:6])
        self.snowdrifts = build_display_snowdrifts().to_blender(
            "Display Array / sculpted 3D snowdrifts", court, [snow_drift_material()],
        )
        self.snowdrifts.data.polygons.foreach_set("use_smooth", [True] * len(self.snowdrifts.data.polygons))
        self.snowdrifts.data.update()
        officer = build_soldier("officer", armor[2], helmet, templates, "Summit officer source")
        for obj in (officer.body, officer.helmet):
            obj.location.z = -14_000
        fire_mesh = _flame_mesh(platform, fire)
        outer = collection(scene, "08 / Outer Basin stone ramparts and signal towers")
        outer_torches, clearances = basin_relief(outer, stone, structures)
        self.floorplan_strength, self.wall_beacons = ground_assets(
            environment, stone, fire, fire_mesh, self.signals, self.floorplan, outer_torches,
        )
        self.die_modifiers, self.die_reveal, self.die_counts = die_instances(
            collection(scene, "10 / VLSI stone die"), templates, self.circuit, self.floorplan,
            stone[0], fire[0], clearances,
        )
        self.braziers = pyramid(platform, lights, stone, structures, fire_mesh, officer)
        self.tower_fire = tower_hearth(platform, lights, fire_mesh, hero_brazier_material())
        self.cavalry, self.charge_pennants = cavalry(horsemen, templates, lights, armor, helmet, poles,
                                                    fire, structures, self.frame_scale)
        self.airborne = self.rain = None
        self.lightning = ()
        self.trails = ()
        if args.mode == "final":
            particles = collection(scene, "11 / Airborne particles and hoof dust")
            self.airborne = AirborneParticles(particles, templates, self.display_fire[0], self.tower_fire[0],
                                               self.braziers)
            self.rain = RainStreaks(particles, templates)
            self.lightning = storm_lightning(particles, lights, bpy.data.objects["Inner rocky foothills"])
            self.trails = courier_puffs(particles, len(self.cavalry))
        audio = PROJECT / "audio/epiphany_48s.wav"
        strip = scene.sequence_editor_create().strips.new_sound("Epiphany · first 48 seconds", str(audio), 1, 0)
        scene.render.use_sequencer = False
        self.music = {"file": str(audio.relative_to(PROJECT)), "first_frame": strip.frame_final_start,
                      "end_frame_exclusive": strip.frame_final_end}
        for label, frame in (("Display Array", 0), ("Bus swell", 288), ("CPU surge", 576),
                             ("Aerial climax", 864), ("Fade to black", 1116)):
            scene.timeline_markers.new(label, frame=int(frame * self.frame_scale))
        self.fade = self.cloud_drift = None
        self.dust_clocks = ()
        if args.mode == "final":
            self.cloud_drift = shadow_stencil(environment)
            self.dust_clocks = basin_dust(collection(scene, "09 / Animated volumetric dust"))
            self.fade, self.grain, self.lens_weather = compositor(scene)
        elif args.mode == "clay":
            scene.view_layers[0].material_override = solid("Neutral clay", (0.49, 0.47, 0.44), rough=0.77)
        else:
            scene.view_layers[0].material_override = wire_material()
        self.snow_sockets, self.wet_sockets = (
            [mat.node_tree.nodes[name].outputs[0] for mat in bpy.data.materials
             if mat.node_tree is not None and name in mat.node_tree.nodes]
            for name in ("Winter snow", "Rain wetness")
        )
        bpy.app.handlers.frame_change_pre.append(self._motion_frame)
        print(f"Scene ready: {2 * len(self.close_signals)} hero flags, {len(self.cavalry)} couriers, "
              f"36 basin watchtowers and {len(self.wall_beacons)} Great Wall beacons.",
              flush=True)

    @property
    def garrison(self):
        """Displayed gate flags for the original framing preflight."""
        frame = (self.scene.frame_current + self.scene.frame_subframe) / self.frame_scale
        return tuple(pair[int(state >= .5)] for (_, pair), state in zip(self.close_signals, hero_signals(frame)))

    def _apply_weather(self, frame):
        weights = weather_weights(frame)
        winter, gale, storm, dawn = weights
        for socket, value in zip(self.sky_transitions, (1 - winter, storm + dawn, dawn)):
            socket.default_value = value
        self.sky_sweep.default_value = solar_azimuth_sweep(frame)
        pulses = [float(storm) * min(1., exp(-.5 * ((frame - center) / 1.35)**2)
                             + .33 * exp(-.5 * ((frame - center - 4.) / 1.3)**2))
                  if -3.0 <= frame - center <= 6.5 else 0. for center in LIGHTNING_FRAMES]
        flash = sum(pulses)
        for (bolt, controls, source, impact), pulse in zip(self.lightning, pulses):
            bolt.hide_render = pulse < .09
            for strength, peak in controls:
                strength.default_value = peak * pulse
            source.data.energy = 23_000_000. * pulse
            impact.data.energy = 8_500_000. * pulse
        if self.rain is not None:
            self.rain.flash.default_value = flash
        self.sky_fill.default_value = weights @ (.79, .79, .68, .78) + .55 * flash
        self.sky_exposure.default_value = 1. + .48 * flash
        self.sky_tint.default_value = (*(weights @ (
            (.54, .75, 1.14), (1.18, .87, .58), (.46, .60, .96), (.98, .63, .70)
        )), 1.)
        self.key_sun.energy = weights @ (1.93, 3.82, 1.55, 5.55)
        self.key_sun.color = weights @ ((1, .77, .54), (1, .65, .30), (.66, .78, .98), (1, .59, .235))
        self.key_sun.angle = radians(.42 + 20. * storm)
        for socket in self.wet_sockets:
            socket.default_value = storm
        # Thick snow blanket completely covers ground in Beat 1 (f000-f205), then gradually melts (f205-f390).
        snow_cover = float(1.0 - smooth01((frame - 205.0) / 185.0))
        for socket in self.snow_sockets:
            socket.default_value = snow_cover
        self.snowdrifts.location.z = -0.34 * (1.0 - snow_cover)
        self.snowdrifts.hide_render = snow_cover < 0.02
        if self.airborne is not None:
            self.airborne.frost.default_value = winter
        if self.cloud_drift is not None:
            drift, clearing = self.cloud_drift
            drift.default_value = frame * .09
            clearing.default_value = weights @ (.045, .027, -.055, .28)
        tint = weights @ ((.74, .82, .94), (.81, .58, .32), (.42, .50, .62), (.75, .46, .33))
        for (clock, gain, color), density in zip(self.dust_clocks, ((.92, 1.66, 1.35, .59), (.85, 1.25, 1.15, .47))):
            clock.default_value = frame
            gain.default_value = weights @ density
            color.default_value = (*tint, 1.)

    def _flag_states(self, frame):
        flags = flag_states(frame, self.station_phase[0])
        court, addresses = self.court_clock
        flags[court] = self.circuit.court_states(frame, addresses)
        return flags

    def set_frame(self, output_frame):
        """Prepare frame-locked clocks and textures before sampling the shutter."""
        frame = output_frame / self.frame_scale
        pose = camera_pose(frame)
        # Hold the same crowd membership at all shutter times so instances keep their motion IDs.
        self.rank_view.default_value = pose.location
        self._apply_weather(frame)
        upload(self.signals, self.circuit.stage_map(frame))
        upload(self.floorplan, self.circuit.update_floorplan(frame))
        if self.fade is not None:
            self.fade.default_value = picture_fade(frame)
            update_grain(self.grain, output_frame)
            winter, _, storm, _ = weather_weights(frame)
            resolution = self.scene.render.resolution_x, self.scene.render.resolution_y
            for image, plate in zip(self.lens_weather, lens_weather_plates(resolution, frame, winter, storm)):
                upload(image, plate)
        self.scene.frame_set(output_frame)
        return pose

    def _motion_frame(self, scene, _depsgraph=None):
        # Cycles calls frame_change_pre for both edges of the shutter as well as its center.
        if scene != self.scene:
            return
        frame = (scene.frame_current + scene.frame_subframe) / self.frame_scale
        pose = camera_pose(frame)
        camera_matrix, _ = pose.matrices()
        self.camera.matrix_world = Matrix(camera_matrix)
        self.camera.data.lens = pose.lens
        dof = self.camera.data.dof
        dof.focus_distance, dof.aperture_fstop = focus_settings(frame, pose)
        music = float(musical_drive(frame))
        _, yaw, randomness = self.station_phase
        flags = self._flag_states(frame)
        flags = flags**2 / (flags**2 + (1 - flags)**2)
        breeze = np.sin(frame * .345 + randomness)
        mesh = self.regiment.data
        for (hand, side), arm, raised in zip(SIGNAL_HANDS, self.rank_arms, (1 - flags, flags)):
            angle = signal_arm_angle(raised, side)
            grip = signal_grip(arm, angle)
            pitch, lean, heading = signal_flag_angles(raised, side, breeze)
            write_station_vectors(mesh, f"{hand}_grip", station_offset(grip, yaw))
            write_station_vectors(mesh, f"{hand}_arm_euler", np.column_stack((np.zeros_like(angle), angle, yaw)))
            write_station_vectors(mesh, f"{hand}_flag_euler", np.column_stack((pitch, lean, heading + yaw)))
            width = SIGNAL_FLAG_SCALE * (.62 + .38 * raised)
            write_station_vectors(mesh, f"{hand}_flag_scale",
                                  np.column_stack((width, np.full_like(width, SIGNAL_FLAG_SCALE),
                                                   np.full_like(width, SIGNAL_FLAG_SCALE))))
        mesh.update()
        for i, flag in enumerate(self.rank_flags):
            phase = 2 * np.pi * (i % RANK_WIND_PHASES) / RANK_WIND_PHASES + .83 * (i >= RANK_WIND_PHASES)
            update_hero_flag(flag, frame, phase, .82, (0., -.58, -.80), (.32, -.85, .10), detail=False)
        close_states = (*(state**2 / (state**2 + (1 - state)**2) for state in hero_signals(frame)),
                        *flags[self.close_indices])
        close_breeze = (*(sin(frame * .345 + i * .83) for i in range(len(HERO_GATE))),
                        *breeze[self.close_indices])
        gravity, gale = Vector((0., 0., -1.)), Vector(BLIZZARD_WIND)
        for i, ((parts, pair), state, wind) in enumerate(zip(self.close_signals, close_states, close_breeze)):
            body = parts.body
            phase = i * 1.63
            breath = sin(frame * .067 + phase)
            body.rotation_euler.x = .055 + .032 * sin(.82 * i) + .016 * breath
            body.rotation_euler.y = .025 * sin(.97 * i + .4) + .013 * sin(frame * .073 + phase + .88)
            parts.helmet.rotation_euler = (-.035 - .035 * sin(.91 * i), .031 * sin(.77 * i), .049 * sin(1.7 * i))
            body.scale.z = 1 + .0038 * breath
            angles = [signal_arm_angle(raised, side) for (_, side), raised in zip(SIGNAL_HANDS, (1 - state, state))]
            move_hero_arms(parts, angles)
            for (_, side), flag, arm, raised, angle in zip(SIGNAL_HANDS, pair, parts.arms, (1 - state, state), angles):
                flag.location = signal_grip(arm, angle)
                flag.rotation_euler = Euler(signal_flag_angles(raised, side, wind))
                local = (body.rotation_euler.to_matrix() @ flag.rotation_euler.to_matrix()).transposed()
                update_hero_flag(flag, frame, .71 * i + .92 * side, raised, local @ gravity, local @ gale)
        self.standard.rotation_euler = (.065 * sin(frame * .090), .11 + .055 * sin(frame * .075),
                                       np.pi / 2 + .19 * sin(frame * .066 + 1.2))
        local = self.standard.rotation_euler.to_matrix().transposed()
        update_hero_flag(self.standard, frame, 2.11, 1., local @ gravity, local @ gale)
        _, glow, fire_clock = self.display_fire
        flicker = .91 + .18 * sin(frame * .39) + .09 * sin(frame * 1.37 + .64)
        fire_clock.default_value = frame
        glow.data.energy = 285 * flicker
        fire, glow = self.tower_fire
        flicker = .90 + .17 * sin(frame * .33 + 1.9) + .08 * sin(frame * .91)
        fire.scale = (.84, .84, .86 * flicker)
        fire.rotation_euler.z = .30 * sin(frame * .14)
        glow.data.energy = 145 * flicker
        for i, (flame, lamp) in enumerate(self.braziers):
            beat = .84 + .12 * sin(frame * .27 + i) + .07 * sin(frame * .72 + i * 4)
            flame.scale = (2.7, 2.7, 3.45 * beat)
            flame.rotation_euler.z = frame * .07 + i
            lamp.data.energy = 1800 * beat
        for i, flame in enumerate(self.wall_beacons):
            flame.scale.z = 52. * (.88 + .15 * sin(frame * .39 + i * 2.2))
        for (root, crew, lamp), rider in zip(self.cavalry, cavalry_messengers(frame)):
            elevation = deck_height(rider.y) if rider.direction == "main" else CAUSEWAY_DECK
            vx, vy = rider.velocity
            grade = 0.
            if rider.direction == "main":
                dy = .80 * vy / np.hypot(vx, vy)
                grade = (deck_height(rider.y + dy) - deck_height(rider.y - dy)) / 1.60
            root.rotation_euler = (atan2(grade, 1.), 0, -atan2(vx, vy))
            root.location = (rider.x, rider.y, elevation + .025)
            root.scale = (rider.visibility,) * 3
            for obj in crew:
                obj.rotation_euler.x = .22 + .095 * sin(rider.phase + .2)
                obj.location.z = 1.38 + .099 * sin(rider.phase + .34) + .027 * sin(2 * rider.phase)
            if lamp is not None:
                lamp.data.energy = rider.visibility * (172 + 135 * rider.strength * music)
        for i, pennant in enumerate(self.charge_pennants):
            update_charge_pennant(pennant, frame, .73 * i)
        if self.airborne is not None:
            self.airborne.move(frame, pose.location)
            _, gale, storm, _ = weather_weights(frame)
            rain = storm * smooth01((frame - 544.) / 24.) * (1. - smooth01((frame - 864.) / 40.))
            self.rain.move(frame, pose.location, rain)
            move_courier_puffs(self.trails, frame, pose.location, gale)


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    production = Production(args)
    meta = {
        "blender": bpy.app.version_string, "device": production.device, "sky": production.sky,
        "resolution": args.res, "samples": args.samples, "noise_threshold": args.noise_threshold,
        "mode": args.mode, "fps": production.fps,
        "agx_look": production.scene.view_settings.look, "frames": [],
    }
    meta.update({"timeline_frames": production.scene.frame_end + 1, "score": production.music,
                 "persistent_data": production.scene.render.use_persistent_data,
                 "vlsi_instances": production.die_counts,
                 "motion_blur_shutter": SHUTTER if production.scene.render.use_motion_blur else 0.,
                 "particles": {**production.airborne.counts, "rain_streaks": production.rain.count}
                 if production.airborne else {},
                 "couriers": len(production.cavalry),
                 "lightning_cues": LIGHTNING_FRAMES if production.lightning else (),
                 "great_wall_beacons": len(production.wall_beacons),
                 "hoof_dust_puffs": sum(map(len, production.trails))})
    suffix = "" if args.mode == "final" else f"_{args.mode}"
    for frame in args.frames:
        pose = production.set_frame(frame)
        filename = f"f{frame:04d}{suffix}.png"
        production.scene.render.filepath = str(args.out_dir / filename)
        start = perf_counter()
        bpy.ops.render.render(write_still=True)
        duration = perf_counter() - start
        camera_matrix, projection = pose.matrices(args.res)
        meta["frames"].append({
            "frame": frame, "authored_frame": frame / production.frame_scale,
            "file": filename, "seconds": round(duration, 3),
            "location": pose.location, "target": pose.target, "lens_mm": pose.lens,
            "focus_distance_m": production.camera.data.dof.focus_distance,
            "f_stop": production.camera.data.dof.aperture_fstop,
            "vertical_fov_deg": float(np.degrees(pose.vertical_fov(args.res))),
            "camera_to_world": camera_matrix.tolist(), "projection": projection.tolist(),
            "clip_near_far": (CLIP_START, CLIP_END),
        })
        (args.out_dir / f"render_metrics{suffix}.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(f"{filename} rendered in {duration:.2f}s on {production.device}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        # Background Blender otherwise reports a successful process on Python errors.
        import traceback

        traceback.print_exc()
        sys.exit(1)
