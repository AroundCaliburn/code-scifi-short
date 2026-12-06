"""Verify V4 assets, physical flags, architecture and camera clearances without rendering."""
import sys
from pathlib import Path
from types import SimpleNamespace

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scenes.build_and_render import Production
from scenes.camera_rig import ANCHORS, CLIP_START, FRAME_COUNT, camera_pose, picture_fade
from sim.circuit_sim import hero_signals
from sim.stage_layout import (HERO_GATE, PITS, PYLONS, PYRAMID_CENTER, PYRAMID_HALF, PYRAMID_RISE,
                              PYRAMID_ROWS, PYRAMID_TREAD, deck_height, display_height, pyramid_stations)
from wlib.dae_loader import DAE_DIRECTORY, read_dae
from wlib.soldier import SOLDIER_HEIGHT


def verify_mesh(mesh, file):
    assert mesh.vertices and mesh.polygons and mesh.uv_layers.active, file
    assert len(mesh.uv_layers.active.uv) == len(mesh.loops), file
    coords = np.array([tuple(vertex.co) for vertex in mesh.vertices])
    assert np.isfinite(coords).all() and np.all(np.ptp(coords, axis=0) > 0), file
    uv = np.array([tuple(entry.vector) for entry in mesh.uv_layers.active.uv])
    assert np.isfinite(uv).all() and np.all(np.ptp(uv, axis=0) > 0), file
    return np.round(coords.min(axis=0), 4).tolist(), np.round(coords.max(axis=0), 4).tolist()


def verify_path():
    """Check ground, terraces, bridge ramp, and maximum pylon volumes at subframes."""
    for frame in np.arange(0, FRAME_COUNT, .5):
        x, y, z = camera_pose(frame).location
        assert z > .90, (frame, "ground")
        if -70 < x < -10.8 and -48 < y < 49:
            assert z > display_height(x) + 2.45, (frame, "display")
        if abs(x) < 7.9 and 32 < y < 462:
            assert z > deck_height(y) + 2.6, (frame, "main bus")
        radius = max(abs(x), abs(y - PYRAMID_CENTER[1]))
        if radius < PYRAMID_HALF + 1:
            row = max(1, min(PYRAMID_ROWS, 1 + int((PYRAMID_HALF - radius) / PYRAMID_TREAD)))
            assert z > row * PYRAMID_RISE + 3.5, (frame, "pyramid")
        for px, py, height in PYLONS:
            if abs(x - px) < height * .24 and abs(y - py) < height * .22:
                assert z > height * 1.25 + 1.5, (frame, "pylon")


def verify():
    verify_path()
    args = SimpleNamespace(device="CPU", samples=4, res=(480, 270), sky="numpy",
                           frames=(ANCHORS[0],), mode="final")
    production = Production(args)
    assert production.scene.frame_start == 0 and production.scene.frame_end == 1151
    assert production.scene.render.use_persistent_data
    assert production.music["first_frame"] == 0 and production.music["end_frame_exclusive"] == 1152
    for file in sorted(DAE_DIRECTORY.glob("*.dae")):
        for data in read_dae(file):
            mesh = data.to_blender(f"preflight / {file.stem}")
            lo, hi = verify_mesh(mesh, file.name)
            print(f"{file.name}: {len(mesh.vertices)} vertices, {len(mesh.polygons)} faces, "
                  f"{len(mesh.loops)} UV corners. Bounds {lo} — {hi}", flush=True)
            bpy.data.meshes.remove(mesh)
    horse = bpy.data.objects["Horse.glb / animated source"]
    lo, hi = verify_mesh(horse.data, horse.name)
    assert len(horse.data.shape_keys.key_blocks) > 10
    animated = bpy.data.objects["Courier 1 / Horse.glb"].data.shape_keys
    assert animated.animation_data.nla_tracks[0].strips[0].action is not None
    print(f"Horse.glb: {len(horse.data.vertices)} vertices, {len(horse.data.polygons)} faces, "
          f"{len(horse.data.loops)} UV corners. Bounds {lo} — {hi}", flush=True)
    body = bpy.data.objects["Rank infantry source / armor"].data
    helmet = bpy.data.objects["Rank infantry source / helmet"].data
    height = max(v.co.z for m in (body, helmet) for v in m.vertices)
    assert abs(height - SOLDIER_HEIGHT) < 1e-5
    assert len(pyramid_stations()) == 13_048
    towers = [obj for obj in production.scene.objects
              if obj.type == "MESH" and obj.data.name.startswith("han_great_tower")]
    assert len(towers) == 36
    gobo = bpy.data.objects["Cloud shadow stencil / shadow rays only"]
    assert gobo.visible_shadow and not gobo.visible_camera and not gobo.visible_diffuse
    palette = [*production.fabrics[0], *production.fabrics[1], *(
        material for material in bpy.data.materials if material.name.startswith(
            ("Dry Poly Haven", "CPU treads", "Sunken formations")))]
    for material in palette:
        assert not any(node.type == "EMISSION" for node in material.node_tree.nodes), material.name
        assert all(node.inputs["Emission Strength"].default_value == 0 and
                   not node.inputs["Emission Strength"].is_linked
                   for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED"), material.name
    white = production.fabrics[1][0].node_tree
    assert any(node.type == "BSDF_TRANSLUCENT" for node in white.nodes)
    for flag in (*production.garrison, *production.rank_flags):
        assert flag.data.uv_layers.get("Weave") and flag.data.shape_keys.key_blocks.get("Wind ripple")
    assert hero_signals(120) == (1, 1, 0)
    assert picture_fade(1116) == 1 and picture_fade(1151) == 0
    for frame in ANCHORS:
        pose = production.set_frame(frame)
        bpy.context.view_layer.update()
        scene, camera = production.scene, production.camera
        depsgraph = bpy.context.evaluated_depsgraph_get()
        aim = world_to_camera_view(scene, camera, Vector(pose.target))
        assert abs(aim.x - .5) < 1e-4 and abs(aim.y - .5) < 1e-4
        assert aim.z > CLIP_START
        dirs = [camera.matrix_world.to_3x3() @ Vector(direction) for direction in (
            (0, 0, -1), (0, 0, 1), (-1, 0, 0), (1, 0, 0), (0, 1, 0), (0, -1, 0))]
        origin = Vector(pose.location)
        assert all(not scene.ray_cast(depsgraph, origin, d, distance=.5)[0] for d in dirs), frame
        if frame == ANCHORS[0]:
            for x, y in HERO_GATE:
                for z in (display_height(x) + .1, display_height(x) + 2.15):
                    p = world_to_camera_view(scene, camera, Vector((x, y, z)))
                    assert 0 < p.x < 1 and 0 < p.y < 1 and p.z > CLIP_START, (frame, x, y, z)
            for flag, state in zip(production.garrison, hero_signals(frame)):
                assert flag.material_slots[2].material == production.fabrics[int(state >= .5)][0]
                evaluated = flag.evaluated_get(depsgraph)
                cloth_indices = {i for face in evaluated.data.polygons if face.material_index >= 2
                                 for i in face.vertices}
                for index in cloth_indices:
                    xyz = evaluated.matrix_world @ evaluated.data.vertices[index].co
                    p = world_to_camera_view(scene, camera, xyz)
                    assert 0 < p.x < 1 and 0 < p.y < 1 and p.z > CLIP_START, (frame, flag.name, tuple(p))
        if frame == ANCHORS[-1]:
            for pit in PITS:
                p = world_to_camera_view(scene, camera, Vector((pit.x, pit.y, 0)))
                assert 0 < p.x < 1 and 0 < p.y < 1 and p.z > CLIP_START, (frame, pit)
        print(f"f{frame:04d}: aim verified, no surfaces inside the 0.5 m camera clearance.", flush=True)
    print("V4 preflight passed. Physical flags, shared wave states, dry ground and 36 watchtowers verified.",
          flush=True)


if __name__ == "__main__":
    verify()
