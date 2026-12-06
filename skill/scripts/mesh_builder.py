"""Batch procedural mesh parts with NumPy and export to OBJ or Blender.

Matrices multiply column vectors. Cylinders and prisms are centered along local
Z, and tori lie in the local XY plane. Dimensions use the caller's scene units.
"""

import argparse
from collections.abc import Mapping
from operator import index
from pathlib import Path

import numpy as np


def _vector(value, size, name):
    value = np.asarray(value, dtype=np.float64)
    if value.shape != (size,) or not np.isfinite(value).all():
        raise ValueError(f"{name} must contain {size} finite values")
    return value


def _positive(value, name):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def _at_least(value, minimum, name):
    value = index(value)
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def _unit(vector, name):
    magnitude = np.max(np.abs(vector))
    if magnitude == 0 or not np.isfinite(magnitude):
        raise ValueError(f"{name} must have a finite, nonzero direction")
    scaled = vector / magnitude
    return scaled / np.linalg.norm(scaled)


def T(x, y, z):
    """Return a 4×4 translation matrix."""
    transform = np.eye(4)
    transform[:3, 3] = _vector((x, y, z), 3, "translation")
    return transform


def R(axis, angle):
    """Return a right-handed axis-angle rotation, with angle in radians."""
    if isinstance(axis, str):
        axes = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}
        if axis.lower() not in axes:
            raise ValueError("axis must be x, y, z, or a three-component vector")
        axis = axes[axis.lower()]
    x, y, z = _unit(_vector(axis, 3, "axis"), "axis")
    angle = float(angle)
    if not np.isfinite(angle):
        raise ValueError("angle must be finite")
    sine, cosine = np.sin(angle), np.cos(angle)
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    transform = np.eye(4)
    transform[:3, :3] = np.eye(3) + sine * skew + (1 - cosine) * (skew @ skew)
    return transform


def S(sx, sy, sz):
    """Return a 4×4 scale matrix."""
    return np.diag([*_vector((sx, sy, sz), 3, "scale"), 1.0])


def frame_from_axis(p0, p1):
    """Center a right-handed frame between p0 and p1 with +Z toward p1."""
    start = _vector(p0, 3, "p0")
    end = _vector(p1, 3, "p1")
    z_axis = _unit(end - start, "p1 - p0")
    guide = np.eye(3)[np.argmin(np.abs(z_axis))]
    x_axis = _unit(guide - (guide @ z_axis) * z_axis, "frame X")
    y_axis = np.cross(z_axis, x_axis)
    transform = np.eye(4)
    transform[:3, :3] = np.column_stack((x_axis, y_axis, z_axis))
    transform[:3, 3] = 0.5 * start + 0.5 * end
    return transform


class MeshBuilder:
    """Accumulate indexed polygon parts and their integer material slots.

    Each add call counts as one part. Vertices are shared by faces within each
    part, while different parts keep independent indices. Stats count an n-gon
    as n - 2 triangles and exports keep the original polygon topology.
    """

    def __init__(self):
        self._vertex_blocks = []
        self._faces = []
        self._material_ids = []
        self._vertex_count = 0
        self._triangle_count = 0

    def add(self, verts, faces, mat_id=0):
        """Add a nonempty polygon mesh with zero-based, part-local face indices."""
        verts = np.array(verts, dtype=np.float64, copy=True)
        if (
            verts.ndim != 2
            or verts.shape[1] != 3
            or len(verts) == 0
            or not np.isfinite(verts).all()
        ):
            raise ValueError("verts must be a nonempty N × 3 array of finite values")
        mat_id = _at_least(mat_id, 0, "mat_id")
        part_faces = []
        triangle_count = 0
        offset = self._vertex_count
        for face in faces:
            local = tuple(index(i) for i in face)
            if len(local) < 3 or len(set(local)) != len(local):
                raise ValueError("a face needs at least three distinct vertices")
            if min(local) < 0 or max(local) >= len(verts):
                raise ValueError("face index outside the part's vertex array")
            part_faces.append(tuple(offset + i for i in local))
            triangle_count += len(local) - 2
        if not part_faces:
            raise ValueError("faces must contain at least one polygon")

        self._vertex_blocks.append(verts)
        self._faces.extend(part_faces)
        self._material_ids.extend([mat_id] * len(part_faces))
        self._vertex_count += len(verts)
        self._triangle_count += triangle_count

    def _add_primitive(self, verts, faces, transform, mat_id):
        if transform is not None:
            transform = np.asarray(transform, dtype=np.float64)
            if (
                transform.shape != (4, 4)
                or not np.isfinite(transform).all()
                or not np.array_equal(transform[3], [0, 0, 0, 1])
            ):
                raise ValueError("X must be a finite 4×4 affine matrix")
            linear = transform[:3, :3]
            orientation, _ = np.linalg.slogdet(linear)
            if orientation == 0:
                raise ValueError("X must have a nonsingular linear transform")
            verts = verts @ linear.T + transform[:3, 3]
            if orientation < 0:
                faces = [face[::-1] for face in faces]
        self.add(verts, faces, mat_id)

    def box(self, size, X=None, mat_id=0):
        """Add a centered box with scalar size or an (x, y, z) size."""
        if np.ndim(size) == 0:
            size = (size, size, size)
        sx, sy, sz = _vector(size, 3, "size")
        if min(sx, sy, sz) <= 0:
            raise ValueError("box dimensions must be positive")
        self.prism(
            [(-sx / 2, -sy / 2), (sx / 2, -sy / 2),
             (sx / 2, sy / 2), (-sx / 2, sy / 2)],
            sz, X, mat_id,
        )

    def cylinder(self, radius, length, X=None, mat_id=0, seg=16):
        """Add a closed cylinder along local Z."""
        radius = _positive(radius, "radius")
        seg = _at_least(seg, 3, "seg")
        angles = np.arange(seg) * (2 * np.pi / seg)
        ring = radius * np.column_stack((np.cos(angles), np.sin(angles)))
        self.prism(ring, length, X, mat_id)

    def tube(self, p0, p1, radius, mat_id=0, seg=12):
        """Add a closed cylindrical strut with end-cap centers at p0 and p1."""
        transform = frame_from_axis(p0, p1)
        delta = np.asarray(p1, dtype=np.float64) - np.asarray(p0, dtype=np.float64)
        length = np.hypot.reduce(delta)
        self.cylinder(radius, length, transform, mat_id, seg)

    def torus(self, major_r, minor_r, X=None, mat_id=0, seg_major=32, seg_minor=12):
        """Add a ring torus with its hole on local Z."""
        major_r = _positive(major_r, "major_r")
        minor_r = _positive(minor_r, "minor_r")
        if major_r <= minor_r:
            raise ValueError("major_r must be larger than minor_r")
        seg_major = _at_least(seg_major, 3, "seg_major")
        seg_minor = _at_least(seg_minor, 3, "seg_minor")
        u = np.arange(seg_major)[:, None] * (2 * np.pi / seg_major)
        v = np.arange(seg_minor)[None, :] * (2 * np.pi / seg_minor)
        radial = major_r + minor_r * np.cos(v)
        z = np.broadcast_to(minor_r * np.sin(v), (seg_major, seg_minor))
        verts = np.stack((radial * np.cos(u), radial * np.sin(u), z), axis=-1)
        grid = np.arange(seg_major * seg_minor).reshape(seg_major, seg_minor)
        next_u = np.roll(grid, -1, axis=0)
        next_v = np.roll(grid, -1, axis=1)
        faces = np.stack((grid, next_u, np.roll(next_u, -1, axis=1), next_v), axis=-1)
        self._add_primitive(verts.reshape(-1, 3), faces.reshape(-1, 4), X, mat_id)

    def prism(self, poly_2d, depth, X=None, mat_id=0):
        """Extrude a simple planar XY contour, accepting either winding.

        Concave caps remain n-gons. Supply each contour vertex once and let the
        consuming renderer tessellate the cap.
        """
        depth = _positive(depth, "depth")
        poly = np.asarray(poly_2d, dtype=np.float64)
        if (
            poly.ndim != 2
            or poly.shape[1] != 2
            or len(poly) < 3
            or not np.isfinite(poly).all()
        ):
            raise ValueError("poly_2d must contain at least three finite XY points")
        if len(np.unique(poly, axis=0)) != len(poly):
            raise ValueError("poly_2d must contain distinct points")
        shifted = poly - poly[0]
        scale = np.max(np.abs(shifted))
        scaled = shifted / scale
        x, y = scaled.T
        signed_area = x @ np.roll(y, -1) - y @ np.roll(x, -1)
        if not np.isfinite(signed_area) or signed_area == 0:
            raise ValueError("poly_2d must enclose a nonzero area")
        if signed_area < 0:
            poly = poly[::-1]

        count = len(poly)
        verts = np.empty((2 * count, 3))
        verts[:count, :2] = verts[count:, :2] = poly
        verts[:count, 2] = -depth / 2
        verts[count:, 2] = depth / 2
        faces = [tuple(range(count - 1, -1, -1)), tuple(range(count, 2 * count))]
        for i in range(count):
            j = (i + 1) % count
            faces.append((i, j, j + count, i + count))
        self._add_primitive(verts, faces, X, mat_id)

    def stats(self):
        """Return (parts, triangles after tessellation, vertices)."""
        return len(self._vertex_blocks), self._triangle_count, self._vertex_count

    def to_obj(self, path, material_names=None):
        """Write Wavefront OBJ with one-based indices and material labels.

        material_names can be a slot-indexed sequence or a mapping from integer
        IDs to single-token names. Unnamed slots use mat_<id>.
        """
        labels = {}
        for mat_id in set(self._material_ids):
            name = f"mat_{mat_id}"
            if isinstance(material_names, Mapping):
                name = material_names.get(mat_id, name)
            elif material_names is not None and mat_id < len(material_names):
                name = material_names[mat_id]
            if (
                not isinstance(name, str)
                or not name
                or "#" in name
                or any(char.isspace() for char in name)
            ):
                raise ValueError("OBJ material names must be single tokens without #")
            labels[mat_id] = name

        path = Path(path)
        with path.open("w", encoding="utf-8", newline="\n") as output:
            output.write("# Generated by MeshBuilder\n")
            for block in self._vertex_blocks:
                for x, y, z in block:
                    output.write(f"v {x:.15g} {y:.15g} {z:.15g}\n")

            previous_id = None
            for face, mat_id in zip(self._faces, self._material_ids):
                if mat_id != previous_id:
                    output.write(f"usemtl {labels[mat_id]}\n")
                    previous_id = mat_id
                indices = " ".join(str(i + 1) for i in face)
                output.write(f"f {indices}\n")
        return path

    def to_blender(self, name, collection=None, materials=None):
        """Link and return one Blender object with per-polygon material indices.

        Supply Blender materials in slot order. When omitted, named placeholder
        materials are reused or created for all slots up to the largest ID.
        """
        import bpy

        slot_count = max(self._material_ids, default=-1) + 1
        if materials is None:
            materials = []
            for slot in range(slot_count):
                label = f"MeshBuilder_{slot}"
                material = bpy.data.materials.get(label)
                materials.append(material if material is not None else bpy.data.materials.new(label))
        else:
            materials = list(materials)
            if len(materials) < slot_count:
                raise ValueError("materials must cover all used material IDs")

        mesh = bpy.data.meshes.new(name)
        verts = np.concatenate(self._vertex_blocks) if self._vertex_blocks else []
        mesh.from_pydata(verts, [], self._faces)
        for material in materials:
            mesh.materials.append(material)
        if self._faces:
            indices = np.asarray(self._material_ids, dtype=np.int32)
            mesh.polygons.foreach_set("material_index", indices)
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        target = collection if collection is not None else bpy.context.collection
        target.objects.link(obj)
        return obj


def box_truss(mb, p0, p1, width, height, bays=6, strut_r=0.04, mat_id=0):
    """Build four chords, rectangular station ties, and alternating diagonals.

    Width and height are measured between chord centerlines in the local frame.
    """
    width = _positive(width, "width")
    height = _positive(height, "height")
    bays = _at_least(bays, 1, "bays")
    strut_r = _positive(strut_r, "strut_r")
    transform = frame_from_axis(p0, p1)
    start = np.asarray(p0, dtype=np.float64)
    end = np.asarray(p1, dtype=np.float64)
    corners = 0.5 * np.array([[-width, -height], [width, -height],
                              [width, height], [-width, height]])
    offsets = corners @ transform[:3, :2].T
    centers = np.linspace(start, end, bays + 1)
    stations = centers[:, None, :] + offsets
    for corner in range(4):
        mb.tube(stations[0, corner], stations[-1, corner], strut_r, mat_id)
    for station in stations:
        for corner in range(4):
            mb.tube(station[corner], station[(corner + 1) % 4], strut_r, mat_id)
    for bay in range(bays):
        for corner in range(4):
            offset = bay % 2
            a = (corner + offset) % 4
            b = (corner + 1 - offset) % 4
            mb.tube(stations[bay, a], stations[bay + 1, b], strut_r, mat_id)


def spur_gear(mb, X, radius, thickness, teeth=16, mat_id=0):
    """Add a solid decorative gear with trapezoidal teeth and local Z axle."""
    radius = _positive(radius, "radius")
    teeth = _at_least(teeth, 3, "teeth")
    pitch = 2 * np.pi / teeth
    angles = (np.arange(teeth)[:, None] + np.array([0.0, 0.2, 0.55, 0.75])) * pitch
    radii = radius * np.array([0.82, 1.0, 1.0, 0.82])
    contour = np.stack((radii * np.cos(angles), radii * np.sin(angles)), axis=-1)
    mb.prism(contour.reshape(-1, 2), thickness, X, mat_id)


def build_demo(seed=2026):
    """Return an original orbital ring and truss rig with seeded detail."""
    rng = np.random.default_rng(seed)
    mesh = MeshBuilder()
    for z in (-0.45, 0.45):
        mesh.torus(5.2, 0.19, T(0, 0, z), mat_id=0, seg_major=80)
    mesh.cylinder(1.2, 1.5, mat_id=1, seg=24)
    spur_gear(mesh, T(0, 0, 0.85), 1.45, 0.24, teeth=24, mat_id=2)
    for i in range(8):
        angle = 2 * np.pi * i / 8
        axis = np.array([np.cos(angle), np.sin(angle), 0])
        box_truss(mesh, 1.05 * axis, 5.2 * axis, 0.42, 0.54, bays=4, mat_id=1)
        mesh.box((0.60, 0.40, 1.24), R("z", angle) @ T(5.2, 0, 0), mat_id=2)
        for side in (-1, 1):
            for along in (2.0, 3.0, 4.0):
                size = rng.uniform([0.18, 0.08, 0.12], [0.41, 0.19, 0.29])
                placement = R("z", angle) @ T(along, side * 0.29, 0.12)
                mesh.box(size, placement, mat_id=2)
    return mesh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo-out", required=True, type=Path, help="output OBJ path")
    args = parser.parse_args()
    try:
        mesh = build_demo()
        mesh.to_obj(args.demo_out, ("ring", "structure", "detail"))
    except OSError as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    parts, tris, verts = mesh.stats()
    print(f"parts={parts} tris={tris} verts={verts}")


if __name__ == "__main__":
    main()
