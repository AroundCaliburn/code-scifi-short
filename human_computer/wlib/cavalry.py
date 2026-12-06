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


def copy_horse(asset, layer, name, root, phase=0):
    """Use the supplied 15-shape gallop animation with a per-courier NLA phase."""
    horse = asset.object.copy()
    horse.data = asset.object.data.copy()
    horse.name = name
    layer.objects.link(horse)
    horse.hide_render = False
    horse.parent = root
    horse.location = (0.0, 0.0, asset.ground)
    horse.scale = (asset.scale,) * 3
    horse.rotation_euler.z += asset.direction
    keys = horse.data.shape_keys
    keys.animation_data_clear()
    animation = keys.animation_data_create()
    track = animation.nla_tracks.new()
    strip = track.strips.new("Native gallop cycle", 0, asset.action)
    strip.action_slot = asset.slot
    strip.scale = 0.58
    strip.repeat = 60
    strip.frame_start = -30 + phase
    strip.frame_end = 1230
    return horse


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
