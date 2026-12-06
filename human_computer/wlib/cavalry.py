"""Animated Horse.glb couriers and a scaled 0 A.D. chariot."""
from dataclasses import dataclass
import numpy as np

from .dae_loader import ASSETS, DAE_DIRECTORY, read_dae
from .geometry import MeshBuilder, R, T


@dataclass
class HorseAsset:
    object: object
    action: object
    slot: object
    scale: float
    ground: float
    direction: float


def load_horse(collection):
    import bpy

    existing = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(ASSETS / "threejs/Horse.glb"))
    added = list(set(bpy.data.objects) - existing)
    horse = next(obj for obj in added if obj.type == "MESH" and obj.data.shape_keys)
    world = horse.matrix_world.to_3x3()
    native = np.asarray([tuple(world @ v.co) for v in horse.data.vertices])
    scale = 1.68 / (native[:, 2].max() - native[:, 2].min())
    # In the supplied glTF the muzzle points toward Blender local -Y.
    for layer in tuple(horse.users_collection):
        layer.objects.unlink(horse)
    collection.objects.link(horse)
    horse.name = "Horse.glb / animated source"
    horse.hide_render = True
    for polygon in horse.data.polygons:
        polygon.use_smooth = True
    animation = horse.data.shape_keys.animation_data
    return HorseAsset(horse, animation.action, animation.action_slot, scale, -native[:, 2].min() * scale, np.pi)


def copy_horse(asset, layer, name, root, phase=0, frame_scale=1.0):
    """Use the supplied 15-shape gallop animation with a per-courier NLA phase."""
    horse = asset.object.copy()
    horse.data = asset.object.data.copy()
    horse.name = name
    layer.objects.link(horse)
    horse.hide_render = False
    horse.parent = root
    horse.location = (0.0, 0.0, asset.ground)
    horse.scale = (asset.scale,) * 3
    horse.rotation_mode = "XYZ"
    horse.rotation_euler.z = asset.direction
    keys = horse.data.shape_keys
    keys.animation_data_clear()
    animation = keys.animation_data_create()
    track = animation.nla_tracks.new()
    strip = track.strips.new("Native gallop cycle", 0, asset.action)
    strip.action_slot = asset.slot
    strip.scale = .30 * frame_scale
    start = (-30 + phase) * frame_scale
    cycle = (strip.action_frame_end - strip.action_frame_start) * strip.scale
    strip.repeat = np.ceil((1230 * frame_scale - start) / cycle)
    strip.frame_start = start
    strip.frame_end = start + cycle * strip.repeat
    return horse


_PENNANT_U, _PENNANT_V = (a.ravel() for a in np.meshgrid(np.linspace(0, 1, 17), np.linspace(0, 1, 6)))


def _pennant_points(frame, phase):
    u, v = _PENNANT_U, _PENNANT_V
    whip = u * (.19 * np.sin(10 * u + 1.9 * v - .48 * frame + phase)
                + .064 * np.sin(24 * u - 3.9 * v - .84 * frame))
    # Its mast leans astern. The narrowing fly forms a swallowtail.
    z = 1.47 - .42 * v * (1 - .62 * u) - .11 * u + .053 * u * np.cos(14 * u - .62 * frame + phase)
    y = -.35 + .14 * v - 1.90 * u + .41 * u**6 * (1 - np.abs(2 * v - 1))
    return np.column_stack((whip, y, z))


def build_charge_pennant(name, layer, palette, phase):
    mesh = MeshBuilder()
    mesh.tube((0, .08, .22), (0, -.39, 1.57), .019, 0, seg=7)
    mesh.tube((0, -.37, 1.52), (0, -.414, 1.67), .027, 1, seg=7)
    faces, hem = [], []
    for row in range(5):
        for col in range(16):
            a = row * 17 + col
            face = (a, a + 1, a + 18, a + 17)
            (hem if row in (0, 4) else faces).append(face)
    # Keep the animated cloth in one connected sheet for smooth shading.
    mesh.add(_pennant_points(0, phase), faces + hem, 2)
    obj = mesh.to_blender(name, layer, palette)
    for polygon in list(obj.data.polygons)[-len(faces) - len(hem):]:
        polygon.use_smooth = True
    for polygon in list(obj.data.polygons)[-len(hem):]:
        polygon.material_index = 3
    obj.shape_key_add(name="Rest")
    obj.shape_key_add(name="Slipstream").value = 1
    return obj


def update_charge_pennant(flag, frame, phase):
    key = flag.data.shape_keys.key_blocks["Slipstream"]
    points = np.empty((len(key.data), 3), dtype=np.float32)
    key.data.foreach_get("co", points.ravel())
    cloth = _pennant_points(frame, phase)
    points[-len(cloth):] = cloth
    key.data.foreach_set("co", points.ravel())
    flag.data.update()
    flag.data.shape_keys.update_tag()


def build_chariot(material):
    source = read_dae(DAE_DIRECTORY / "han_chariot.dae")[0]
    lo, hi = source.points.min(axis=0), source.points.max(axis=0)
    scale = 2.13 / (hi[0] - lo[0])
    transform = np.diag((scale, scale, scale, 1.0))
    # Align the front tow bar with the +Y direction of the horse convoy.
    transform = R("z", np.pi) @ transform
    transform[2, 3] = -lo[2] * scale
    return source.transformed(transform).to_blender("0 A.D. Han chariot", material)


def saddle_harness(materials, layer):
    """Leather saddle roll above the glTF back, with folded bronze tack."""
    from .geometry import bevel_box, oval
    mesh = MeshBuilder()
    oval(mesh, (0, -0.10, 1.26), (0.31, 0.34, 0.11), 0, sides=12, levels=6)
    bevel_box(mesh, (0.45, 0.30, 0.085), (0, -0.08, 1.35), 0.028, 1)
    return mesh.to_blender("Courier leather saddle", layer, materials)
