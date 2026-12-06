"""Posed 0 A.D. infantry and wind-rippled cloth signal flags."""
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from .dae_loader import DAE_DIRECTORY, read_dae, read_skin
from .geometry import MeshBuilder, R, T, bevel_box, oval, rings, section

SOLDIER_HEIGHT = 1.78
FLAG_TOP = 1.14
FLAG_WIDTH, FLAG_HEIGHT = 1.02, .64
HERO_FLAG_COLS, HERO_FLAG_ROWS = 32, 20
SIGNAL_FLAG_SCALE = .86
SIGNAL_HANDS = (("left", 1), ("right", -1))
HERO_FLAG_UV = tuple(axis.ravel() for axis in np.meshgrid(
    np.r_[0., np.linspace(.022, .978, HERO_FLAG_COLS - 1), 1.],
    np.r_[0., np.linspace(.034, .966, HERO_FLAG_ROWS - 1), 1.],
))


@dataclass(frozen=True)
class SoldierParts:
    body: object
    helmet: object
    arms: tuple = ()
    shoulder_guards: object = None
    rest: np.ndarray | None = None


@dataclass(frozen=True)
class SignalArm:
    shoulder: np.ndarray
    grip: np.ndarray
    weights: np.ndarray
    object: object = None


@lru_cache(maxsize=None)
def _source(filename, place):
    return read_dae(DAE_DIRECTORY / filename, place=place)[0]


@lru_cache(maxsize=3)
def _skin(filename):
    rig = read_skin(DAE_DIRECTORY / filename)
    return rig, dict(zip(rig.joint_names, rig.pivots))


def _rotation(start, goal):
    a, b = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    x, y, z = np.cross(a, b)
    cross = np.array(((0, -z, y), (z, 0, -x), (-y, x, 0)))
    matrix = np.eye(4)
    matrix[:3, :3] += cross + cross @ cross / (1 + a @ b)
    return matrix


def _rotate_at(pivot, source, goal):
    return T(*pivot) @ _rotation(source, goal) @ T(*-pivot)


def _pose(rig, pivots, body, rider, signaling=False):
    transforms, grips = {}, []
    for side, sign in (("L", 1), ("R", -1)):
        elbow, hand = (pivots[f"{joint}_{side}"] for joint in ("forearm", "hand"))
        if rider:
            hip, knee, foot = (pivots[f"{joint}_{side}"] for joint in ("thigh", "leg", "foot"))
            thigh = _rotate_at(hip, knee - hip, (0.46 * sign, -0.78, -0.46))
            bent_knee = (thigh @ np.r_[knee, 1])[:3]
            shin = _rotate_at(bent_knee, thigh[:3, :3] @ (foot - knee), (0.06 * sign, 0.25, -0.94)) @ thigh
            transforms.update({f"thigh_{side}": thigh, f"leg_{side}": shin, f"foot_{side}": shin})
        forearm = (.39 * sign, -.79, .21) if signaling else (.17 * sign, -.47, -.15 if rider else .39)
        distal = _rotate_at(elbow, hand - elbow, forearm)
        for joint in ("forearm", "hand", "finger", "fingertip"):
            transforms[f"{joint}_{side}"] = distal
        grip = hand + (0, -0.075, -0.095)
        grips.append((distal @ np.r_[grip, 1])[:3])
    return rig.deform(body, transforms), grips


def signal_arm_angle(raised, side):
    return side * (.61 - 1.89 * raised)


def _turn_y(points, pivot, angle):
    x, y, z = np.moveaxis(np.asarray(points) - pivot, -1, 0)
    cos, sin = np.cos(angle), np.sin(angle)
    turned_x = x * cos + z * sin
    return np.stack((turned_x, np.broadcast_to(y, turned_x.shape), z * cos - x * sin), axis=-1) + pivot


def signal_grip(arm, angle):
    return _turn_y(arm.grip, arm.shoulder, angle)


def signal_flag_angles(raised, side, breeze):
    """Opposite staff arcs, staggered in depth as the two flags pass."""
    crossing = np.sin(np.pi * raised)
    pitch = side * (1.30 * (1 - raised) + .10 * raised - side * .44 * crossing + .041 * breeze)
    lean = .24 * (1 - raised) + .17 * raised - 1.05 * crossing
    yaw = (0. if side > 0 else np.pi) + side * (.12 + .10 * crossing) + .095 * breeze
    return pitch, lean, yaw


def move_hero_arms(parts, angles):
    points = parts.rest.copy()
    for arm, angle in zip(parts.arms, angles):
        points += (_turn_y(parts.rest, arm.shoulder, angle) - parts.rest) * arm.weights[:, None]
    key = parts.body.data.shape_keys.key_blocks["Signal arms"]
    key.data.foreach_set("co", np.ascontiguousarray(points, dtype=np.float32).ravel())
    parts.body.data.shape_keys.update_tag()


def _mesh_faces(mesh, selected, pivot):
    """Extract an indexed mesh section with its original corner UVs and normals."""
    face_ids = np.flatnonzero(selected)
    faces = [mesh.faces[i] for i in face_ids]
    ids, reindex = np.unique(faces, return_inverse=True)
    corners = (face_ids[:, None] * 3 + np.arange(3)).ravel()
    return replace(mesh, points=mesh.points[ids] - pivot, faces=reindex.reshape(-1, 3).tolist(),
                   normals=mesh.normals[corners] if mesh.normals is not None else None,
                   uv=mesh.uv[corners] if mesh.uv is not None else None,
                   material_ids=tuple(mesh.material_ids[i] for i in face_ids))


def _headgear(style, head):
    name = {
        "trooper": "han_heavy_helmet_b.dae",
        "officer": "han_officer_helmet_01.dae",
        "rider": "han_cavalry_helmet.dae",
    }[style]
    mesh = _source(name, True)
    lo, hi = mesh.points.min(axis=0), mesh.points.max(axis=0)
    scale = 0.62 / (hi[0] - lo[0])
    center = np.array(((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]))
    transform = np.eye(4)
    transform[:3, :3] = np.diag((scale, scale, scale * 0.63))
    transform[:3, 3] = head + (0, -0.015, -0.090) - transform[:3, :3] @ center
    return mesh.transformed(transform)


def _cloth_patch(u, v, phase):
    """Flag in local X/Z, with its hoist pinned to the pole at X=0."""
    sag = .12 * u**1.72
    crease = u * (.087 * np.sin(9.7 * u - 3.2 * v + phase)
                  + .024 * np.sin(17.4 * u + 5.7 * v - phase * .53))
    curling = .032 * u * np.sin(5.0 * u - 3.6 * v + phase)
    return np.column_stack((.025 + FLAG_WIDTH * u - .058 * u**2 * v,
                            crease, FLAG_TOP - FLAG_HEIGHT * v - sag + curling))


def _hero_cloth_patch(frame, phase):
    u, v = HERO_FLAG_UV
    gust = .88 + .23 * np.sin(frame * .049 + phase)
    sail = u**.85 * gust * (
        .135 * np.sin(9.0 * u - 2.9 * v - frame * .101 + phase)
        + .037 * np.sin(18.6 * u + 4.8 * v - frame * .169 - .70 * phase)
        + .013 * np.sin(31 * u - 6.5 * v - frame * .222 + .43 * phase))
    curl = .026 * u * np.sin(6.5 * u - 4.1 * v - frame * .092 + phase)
    hem = (np.maximum(np.abs(2 * u - 1), np.abs(2 * v - 1)) > .96) * .0015 * u
    return np.column_stack((.025 + FLAG_WIDTH * u - .067 * u**2 * v,
                            sail + hem, FLAG_TOP - FLAG_HEIGHT * v - .115 * u**1.72 + curl))


def update_hero_flag(flag, frame, phase):
    """Resolve traveling waves directly at the requested frame with a fixed hoist."""
    wind = flag.data.shape_keys.key_blocks["Wind ripple"]
    patch = _hero_cloth_patch(frame, phase)
    values = np.empty((len(wind.data), 3), dtype=np.float32)
    wind.data.foreach_get("co", values.ravel())
    values[-len(patch):] = patch
    wind.data.foreach_set("co", values.ravel())
    flag.data.shape_keys.update_tag()


def build_flag(name, collection, palette, *, detail=False, phase=0.0):
    """Wood pole and sewn cloth. The origin is the soldier's hand grip."""
    mesh = MeshBuilder()
    mesh.tube((0, 0, -.59), (0, 0, FLAG_TOP + .12), .022, 0, seg=10 if detail else 6)
    if detail:
        mesh.tube((0, 0, FLAG_TOP + .035), (0, 0, FLAG_TOP + .103), .028, 1, seg=12)
        rings(mesh, [section(0, 0, FLAG_TOP + z, w, d, .20 * min(w, d))
                     for z, w, d in ((.09, .042, .016), (.135, .069, .025), (.226, .004, .004))], 1)
        for z in (FLAG_TOP - .019, FLAG_TOP - FLAG_HEIGHT + .024, FLAG_TOP - FLAG_HEIGHT * .54):
            for turn in (-1, 0, 1):
                mesh.torus(.024, .0038, T(0, 0, z + turn * .006) @ R("x", .14),
                           4, seg_major=12, seg_minor=5)
            mesh.tube((.018, -.014, z + .008), (.047, -.005, z - .017), .0043, 4, seg=7)
        rows, cols = HERO_FLAG_ROWS, HERO_FLAG_COLS
        u, v = HERO_FLAG_UV
        patch = _hero_cloth_patch(0, phase)
    else:
        mesh.tube((0, 0, FLAG_TOP + .035), (0, 0, FLAG_TOP + .145), .032, 1, seg=5)
        rows, cols = 3, 8
        u, v = (grid.ravel() for grid in np.meshgrid(np.linspace(0, 1, cols + 1),
                                                    np.linspace(0, 1, rows + 1)))
        patch = _cloth_patch(u, v, phase)
    count = cols + 1
    starts = [row * count + col for row in range(rows) for col in range(cols)]
    faces = [(a, a + 1, a + count + 1, a + count) for a in starts]
    first_vertex = mesh.stats()[2]
    mesh.add(patch, faces, 2)
    obj = mesh.to_blender(name, collection, palette)
    data = obj.data
    uv = data.uv_layers.new(name="Weave")
    for i in range(len(faces)):
        poly = data.polygons[len(data.polygons) - len(faces) + i]
        row, col = divmod(i, cols)
        if detail and (row in (0, rows - 1) or col in (0, cols - 1)):
            poly.material_index = 3
        poly.use_smooth = True
        for loop in poly.loop_indices:
            index = data.loops[loop].vertex_index - first_vertex
            uv.uv[loop].vector = (u[index], 1 - v[index])
    obj.shape_key_add(name="Rest")
    gust = obj.shape_key_add(name="Wind ripple")
    if detail:
        gust.value = 1.0
    else:
        for i, xyz in enumerate(_cloth_patch(u, v, phase + np.pi * .71)):
            gust.data[first_vertex + i].co = xyz
    return obj


def build_soldier(style, armor_material, helmet_material, collection, label=None, *, detail=False, signaling=False):
    """Assemble a 1.78 m soldier. Rider and officer variants share the same meter scale."""
    import bpy

    label = label or style.title()
    filename = "m_armor_tunic_long_sleeves.dae" if style == "trooper" else "m_armor_hero_tunic.dae"
    raw = _source(filename, False)
    rig, pivots = _skin(filename)
    body, grips = _pose(rig, pivots, raw, style == "rider", signaling)
    helmet = _headgear(style, pivots["helmet"])
    foot = raw.points[:, 2].min()
    scale = SOLDIER_HEIGHT / (max(helmet.points[:, 2].max(), raw.points[:, 2].max()) - foot)
    normalize = np.diag((scale, scale, scale, 1.0))
    normalize[2, 3] = -foot * scale
    if style == "rider":
        normalize[2, 3] -= pivots["hip"][2] * scale
    body, helmet = body.transformed(normalize), helmet.transformed(normalize)
    arms, guards, rest = [], None, None
    if signaling:
        for joint_side, grip in zip(("L", "R"), grips):
            arm_joints = ("arm", "forearm", "hand", "finger", "fingertip")
            columns = [rig.joint_names.index(f"{bone}_{joint_side}") for bone in arm_joints]
            arms.append(SignalArm(pivots[f"arm_{joint_side}"] * scale + normalize[:3, 3],
                                  grip * scale + normalize[:3, 3], rig.influences[:, columns].sum(axis=1)))
        if detail:
            rest = body.points.copy()
        else:
            # Use the original sleeves and hands as rigid articulated parts. Overlapping
            # pauldrons cover the join at the shoulder on both ends of the gesture.
            guard_mesh = MeshBuilder()
            torso = np.ones(len(body.faces), dtype=bool)
            faces = np.asarray(body.faces)
            for i, ((hand, side), arm) in enumerate(zip(SIGNAL_HANDS, arms)):
                selected = arm.weights[faces].mean(axis=1) > .47
                part = _mesh_faces(body, selected, arm.shoulder).to_blender(f"{label} {hand} sleeve", armor_material)
                obj = bpy.data.objects.new(f"{label} / {hand} arm", part)
                collection.objects.link(obj)
                arms[i] = replace(arm, object=obj)
                torso &= ~selected
                cap = arm.shoulder + (side * .032, .013, .014)
                oval(guard_mesh, cap, (.113, .119, .113), 0, sides=8, levels=4)
            body = _mesh_faces(body, torso, np.zeros(3))
            guards = guard_mesh.to_blender(f"{label} / shoulder guards", collection, [helmet_material])
    objects = []
    for name, mesh, material in (("armor", body, armor_material), ("helmet", helmet, helmet_material)):
        obj = bpy.data.objects.new(f"{label} / {name}", mesh.to_blender(f"{label} {name}", material))
        collection.objects.link(obj)
        if detail:
            obj.data.polygons.foreach_set("use_smooth", np.ones(len(obj.data.polygons), dtype=np.bool_))
            subdiv = obj.modifiers.new("Hero contours", "SUBSURF")
            subdiv.levels = subdiv.render_levels = 1
        objects.append(obj)
    if rest is not None:
        objects[0].shape_key_add(name="Rest")
        objects[0].shape_key_add(name="Signal arms").value = 1.0
    return SoldierParts(*objects, tuple(arms), guards, rest)


def build_hero_fittings():
    """Lacquered lames with bronze margins, a helmet peak, and a planted ge halberd."""
    armor = MeshBuilder()
    for sign in (-1, 1):
        for layer in range(4):
            frame = (T(sign * (.177 + .034 * layer), .012, 1.427 - .035 * layer)
                     @ R("y", sign * (.34 + .18 * layer)) @ R("z", sign * .16))
            width = .146 - .013 * layer
            bevel_box(armor, (width, .236, .032), (0, 0, 0), .013, 1, frame)
            bevel_box(armor, (width - .015, .221, .025), (0, 0, .014), .008, 0, frame)
            for y in (-.087, .066):
                oval(armor, (0, y, .03), (.011, .011, .008), 1, sides=7, levels=3, transform=frame)
    for z0, rows, columns, depth in ((1.095, 6, 7, -.174), (.797, 3, 7, -.155)):
        for row in range(rows):
            for col in range(columns):
                x = (col - (columns - 1) / 2) * .042 + (.006 if row % 2 else 0)
                y = depth + .066 * (x / .154) ** 2
                frame = T(x, y, z0 + row * .035) @ R("z", x * 3.1)
                bevel_box(armor, (.043, .019, .043), (0, 0, 0), .006, 1, frame)
                bevel_box(armor, (.036, .011, .034), (0, -.010, .001), .004, 0, frame)
    # The padded face wrap and projecting brow recess the face into helmet shadow.
    rings(armor, [section(0, -.008, z, w, d, .028)
                  for z, w, d in ((1.423, .127, .166), (1.488, .171, .197), (1.525, .181, .187))], 3)
    bevel_box(armor, (.233, .076, .031), (0, -.108, 1.538), .013, 0)
    bevel_box(armor, (.203, .019, .012), (0, -.146, 1.539), .004, 1)
    bevel_box(armor, (.052, .116, .028), (0, .027, 1.762), .011, 1)

    weapon = MeshBuilder()
    shaft = T(-.429, .104, .012) @ R("y", -.045) @ R("x", .038)
    weapon.cylinder(.015, 2.055, shaft @ T(0, 0, 1.028), 2, seg=12)
    for height, length in ((.066, .13), (1.947, .095), (2.033, .107)):
        weapon.cylinder(.022, length, shaft @ T(0, 0, height), 1, seg=12)
    outline = [(-.028, 0), (-.050, .12), (-.014, .25), (.0, .276), (.032, .093), (.027, .0)]
    weapon.prism(outline[::-1], .016, shaft @ T(0, 0, 2.023) @ R("x", np.pi / 2), 1)
    hook = [(-.017, -.013), (.119, .018), (.223, .076), (.186, .012), (.061, -.048), (-.025, -.046)]
    weapon.prism(hook[::-1], .015, shaft @ T(0, 0, 2.018) @ R("x", np.pi / 2), 1)
    return armor, weapon
