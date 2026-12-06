"""Static COLLADA meshes and optional bind weights. Blender is only needed to build meshes."""
from dataclasses import dataclass, replace
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

ASSETS = Path(__file__).resolve().parents[1] / "assets"
DAE_DIRECTORY = ASSETS / "0ad/meshes"


@dataclass(frozen=True)
class MeshData:
    name: str
    points: np.ndarray
    faces: tuple
    normals: np.ndarray | None
    uv: np.ndarray | None
    material_ids: tuple
    material_names: tuple

    def transformed(self, matrix):
        linear = matrix[:3, :3]
        points = self.points @ linear.T + matrix[:3, 3]
        normals = self.normals
        if normals is not None:
            normals = normals @ np.linalg.inv(linear)
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        if np.linalg.det(linear) < 0:
            counts = np.cumsum([0, *(len(face) for face in self.faces)])
            reverse = np.concatenate([np.arange(a, b)[::-1] for a, b in zip(counts, counts[1:])])
            return replace(self, points=points, faces=tuple(f[::-1] for f in self.faces),
                           normals=None if normals is None else normals[reverse],
                           uv=None if self.uv is None else self.uv[reverse])
        return replace(self, points=points, normals=normals)

    def to_blender(self, name=None, material=None):
        import bpy

        mesh = bpy.data.meshes.new(name or self.name)
        mesh.from_pydata(self.points.tolist(), [], self.faces)
        if material is not None:
            if not isinstance(material, (tuple, list)):
                material = [material] * max(1, len(self.material_names))
            for slot in material:
                mesh.materials.append(slot)
            if len(material) >= len(self.material_names):
                mesh.polygons.foreach_set("material_index", np.asarray(self.material_ids, dtype=np.int32))
        mesh.update()
        if self.uv is not None:
            uv_layer = mesh.uv_layers.new(name="UVMap")
            uv_layer.uv.foreach_set("vector", np.asarray(self.uv, dtype=np.float32).ravel())
        if self.normals is not None:
            mesh.polygons.foreach_set("use_smooth", np.ones(len(self.faces), dtype=np.bool_))
            mesh.normals_split_custom_set([tuple(normal) for normal in self.normals])
        return mesh


@dataclass(frozen=True)
class Skin:
    joint_names: tuple
    pivots: np.ndarray
    influences: np.ndarray

    def deform(self, mesh, transforms):
        """Apply global posed-joint deltas to the source vertices and corner normals."""
        if len(mesh.points) != len(self.influences):
            raise ValueError("Skin weights and vertex positions have different lengths")
        points = mesh.points.copy()
        normals = None if mesh.normals is None else mesh.normals.copy()
        indices = np.asarray([i for face in mesh.faces for i in face])
        for joint, transform in transforms.items():
            if joint not in self.joint_names:
                continue
            weights = self.influences[:, self.joint_names.index(joint)]
            linear, offset = transform[:3, :3], transform[:3, 3]
            points += weights[:, None] * (mesh.points @ linear.T + offset - mesh.points)
            if normals is not None:
                normals += weights[indices, None] * (mesh.normals @ linear.T - mesh.normals)
        if normals is not None:
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        return replace(mesh, points=points, normals=normals)


def _sources(parent):
    source_map = {}
    for source in parent.findall("source"):
        accessor = source.find("technique_common/accessor")
        if accessor is None:
            continue
        array_id = accessor.get("source", "")[1:]
        array = next((child for child in source if child.get("id") == array_id), None)
        if array is None:
            continue
        stride, offset = int(accessor.get("stride", 1)), int(accessor.get("offset", 0))
        count = int(accessor.get("count", 0))
        payload = array.text or ""
        values = np.fromstring(payload, sep=" ") if array.tag == "float_array" else np.asarray(payload.split())
        source_map[source.get("id")] = values[offset:offset + count * stride].reshape((count, stride))
    return source_map


def _read_mesh(geometry):
    entry = geometry.find("mesh")
    sources = _sources(entry)
    vertices = {v.get("id"): {i.get("semantic"): i.get("source")[1:] for i in v.findall("input")}
                for v in entry.findall("vertices")}
    points, position_id = None, None
    faces, normals, uv, slots, names = [], [], [], [], []
    for primitive in entry:
        if primitive.tag not in ("triangles", "polylist"):
            continue
        inputs = primitive.findall("input")
        stride = 1 + max(int(item.get("offset", 0)) for item in inputs)
        columns = {}
        for item in inputs:
            role, off, source = item.get("semantic"), int(item.get("offset", 0)), item.get("source")[1:]
            if role == "VERTEX":
                columns.update({key: (off, value) for key, value in vertices[source].items()})
            elif role != "TEXCOORD" or "TEXCOORD" not in columns or item.get("set") == "0":
                columns[role] = (off, source)
        corners = np.fromstring(" ".join(p.text or "" for p in primitive.findall("p")), dtype=np.int64, sep=" ")
        corners = corners.reshape(-1, stride)
        count = int(primitive.get("count"))
        lengths = (np.full(count, 3) if primitive.tag == "triangles"
                   else np.fromstring(primitive.findtext("vcount"), dtype=int, sep=" "))
        if len(lengths) != count or sum(lengths) != len(corners) or min(lengths, default=3) < 3:
            raise ValueError(f"{geometry.get('id')}: invalid COLLADA polygon counts")
        off, source = columns["POSITION"]
        if points is None:
            points, position_id = sources[source][:, :3], source
        if source != position_id:
            raise ValueError("Multiple position arrays in one geometry are unsupported")
        groups = np.split(corners[:, off], np.cumsum(lengths)[:-1])
        if any(group.min() < 0 or group.max() >= len(points) for group in groups):
            raise ValueError("COLLADA position index outside its accessor")
        faces.extend(tuple(map(int, group)) for group in groups)
        for role, target, size in (("NORMAL", normals, 3), ("TEXCOORD", uv, 2)):
            if role in columns:
                off, source = columns[role]
                indices = corners[:, off]
                if np.any(indices < 0) or np.any(indices >= len(sources[source])):
                    raise ValueError(f"COLLADA {role} index outside its accessor")
                target.append(sources[source][indices, :size])
        material = primitive.get("material", "")
        if material not in names:
            names.append(material)
        slots.extend([names.index(material)] * count)
    if points is None or not faces:
        raise ValueError(f"No triangles or polygons in {geometry.get('id')}")
    loops = sum(map(len, faces))
    return MeshData(geometry.get("name") or geometry.get("id"), points, tuple(faces),
                    np.concatenate(normals) if sum(map(len, normals)) == loops else None,
                    np.concatenate(uv) if sum(map(len, uv)) == loops else None,
                    tuple(slots), tuple(names))


def _document(path):
    root = ET.parse(path).getroot()
    for node in root.iter():
        node.tag = node.tag.rsplit("}", 1)[-1]
    return root


def _matrix(text):
    return np.fromstring(text, sep=" ").reshape(4, 4)


def _node_transform(node):
    matrix = np.eye(4)
    for entry in node:
        if entry.tag not in ("matrix", "translate", "rotate", "scale"):
            continue
        values = np.fromstring(entry.text, sep=" ")
        part = np.eye(4)
        if entry.tag == "matrix":
            part = values.reshape(4, 4)
        elif entry.tag == "translate":
            part[:3, 3] = values
        elif entry.tag == "scale":
            part[:3, :3] = np.diag(values)
        else:
            x, y, z = values[:3] / np.linalg.norm(values[:3])
            axis = np.array(((0, -z, y), (z, 0, -x), (-y, x, 0)))
            theta = np.deg2rad(values[3])
            part[:3, :3] += np.sin(theta) * axis + (1 - np.cos(theta)) * (axis @ axis)
        matrix = matrix @ part
    return matrix


def read_dae(path, *, place=True):
    """Read geometry with scene node, bind-shape, unit and up-axis conversion."""
    root = _document(path)
    meshes = {node.get("id"): _read_mesh(node) for node in root.findall("library_geometries/geometry")
              if node.find("mesh") is not None}
    if not meshes:
        raise ValueError(f"{path}: no COLLADA meshes")
    if not place:
        return tuple(meshes.values())
    unit = root.find("asset/unit")
    meters = float(unit.get("meter", 1)) if unit is not None else 1.0
    axes = root.findtext("asset/up_axis", "Y_UP").strip()
    to_z = np.eye(4)
    if axes == "Y_UP":
        to_z[:3, :3] = ((1, 0, 0), (0, 0, -1), (0, 1, 0))
    if axes == "X_UP":
        to_z[:3, :3] = ((0, 0, -1), (0, 1, 0), (1, 0, 0))
    to_z[:3, :3] *= meters
    controllers = {node.get("id"): node.find("skin") for node in root.findall("library_controllers/controller")}
    scene_id = root.find("scene/instance_visual_scene")
    scenes = root.findall("library_visual_scenes/visual_scene")
    scene = next((s for s in scenes if scene_id is not None and s.get("id") == scene_id.get("url", "")[1:]),
                 scenes[0] if scenes else None)
    output = []

    def visit(node, parent):
        transform = parent @ _node_transform(node)
        for instance in node:
            target = instance.get("url", "")[1:]
            if instance.tag == "instance_geometry" and target in meshes:
                output.append(meshes[target].transformed(to_z @ transform))
            if instance.tag == "instance_controller" and controllers.get(target) is not None:
                skin = controllers[target]
                bind = skin.findtext("bind_shape_matrix")
                geometry = skin.get("source")[1:]
                output.append(meshes[geometry].transformed(to_z @ transform @ (_matrix(bind) if bind else np.eye(4))))
        for child in node.findall("node"):
            visit(child, transform)

    if scene is not None:
        for node in scene.findall("node"):
            visit(node, np.eye(4))
    return tuple(output) if output else tuple(mesh.transformed(to_z) for mesh in meshes.values())


def read_skin(path):
    """Read the supplied 0 A.D. bind rig in raw mesh coordinates."""
    root = _document(path)
    skin = root.find("library_controllers/controller/skin")
    if skin is None:
        raise ValueError(f"{path}: no skin")
    sources = _sources(skin)
    joints = {item.get("semantic"): item.get("source")[1:] for item in skin.findall("joints/input")}
    names = tuple(sources[joints["JOINT"]].ravel())
    binds = sources[joints["INV_BIND_MATRIX"]].reshape(-1, 4, 4)
    weights = skin.find("vertex_weights")
    inputs = {item.get("semantic"): (int(item.get("offset", 0)), item.get("source")[1:])
              for item in weights.findall("input")}
    count = 1 + max(off for off, _ in inputs.values())
    lengths = np.fromstring(weights.findtext("vcount"), dtype=int, sep=" ")
    pairs = np.fromstring(weights.findtext("v"), dtype=int, sep=" ").reshape(-1, count)
    indices = np.repeat(np.arange(len(lengths)), lengths)
    joint_off, joint_source = inputs["JOINT"]
    weight_off, weight_source = inputs["WEIGHT"]
    local_joints = sources[joint_source].ravel()
    remap = np.asarray([names.index(name) for name in local_joints])
    influences = np.zeros((len(lengths), len(names)))
    valid = pairs[:, joint_off] >= 0
    np.add.at(influences, (indices[valid], remap[pairs[valid, joint_off]]),
              sources[weight_source].ravel()[pairs[valid, weight_off]])
    influences /= np.maximum(influences.sum(axis=1, keepdims=True), 1e-12)
    return Skin(names, np.linalg.inv(binds)[:, :3, 3], influences)
