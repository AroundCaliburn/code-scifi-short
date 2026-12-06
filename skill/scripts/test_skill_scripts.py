"""Verify the standalone geometry and anchor-sheet tools without Blender."""

from collections import Counter
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from anchor_sheet import CELL_BACKGROUND, LABEL_COLOR, TAG_COLOR, make_anchor_sheet
from mesh_builder import MeshBuilder, R, S, T, box_truss, build_demo, frame_from_axis, spur_gear


def read_obj(path):
    """Read the OBJ subset written by the starter exporter."""
    verts, faces, material_changes = [], [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        token, *values = line.split()
        if token == "v":
            verts.append([float(value) for value in values])
        elif token == "f":
            faces.append(tuple(int(value) for value in values))
        elif token == "usemtl":
            material_changes.append(values[0])
    return np.asarray(verts).reshape(-1, 3), faces, material_changes


def rgb_colors(image):
    return set(map(tuple, np.asarray(image).reshape(-1, 3)))


class FileTestCase(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.work = Path(directory.name)

    def run_script(self, name, *args):
        return subprocess.run(
            [sys.executable, str(SCRIPT_DIR / name), *map(str, args)],
            capture_output=True,
            cwd=self.work,
            text=True,
            timeout=30,
        )


class TransformTests(unittest.TestCase):
    def test_column_vector_composition(self):
        point = np.array([1, 2, 3, 1])
        transform = T(3, -1, 5) @ R("z", np.pi / 2) @ S(2, 3, 4)
        np.testing.assert_allclose(transform @ point, [-3, 1, 17, 1], atol=1e-12)

    def test_rotation_about_arbitrary_axis(self):
        axis = np.array([1, 2, -3])
        rotation = R(axis, 0.6)
        np.testing.assert_allclose(rotation[:3, :3] @ axis, axis)
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(4), atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(rotation), 1)

    def test_axis_frame_endpoints_and_basis(self):
        for p0, p1 in [([1, 2, 3], [4, -2, 5]), ([0, 0, 0], [0, 0, -7])]:
            with self.subTest(p0=p0, p1=p1):
                frame = frame_from_axis(p0, p1)
                half = np.linalg.norm(np.subtract(p1, p0)) / 2
                np.testing.assert_allclose(frame @ [0, 0, -half, 1], [*p0, 1], atol=1e-12)
                np.testing.assert_allclose(frame @ [0, 0, half, 1], [*p1, 1], atol=1e-12)
                basis = frame[:3, :3]
                np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=1e-12)
                self.assertAlmostEqual(np.linalg.det(basis), 1)

    def test_invalid_transforms(self):
        for transform, args in [
            (R, ([0, 0, 0], 1)),
            (R, ("bad", 1)),
            (R, ("x", np.inf)),
            (T, (0, 0, np.nan)),
            (S, (1, np.inf, 1)),
            (frame_from_axis, ([1, 2, 3], [1, 2, 3])),
        ]:
            with self.subTest(transform=transform.__name__, args=args):
                with self.assertRaises(ValueError):
                    transform(*args)


class MeshBuilderTests(FileTestCase):
    def export(self, mesh, material_names=None, filename="mesh.obj"):
        return read_obj(mesh.to_obj(self.work / filename, material_names))

    def assert_closed_outward(self, verts, faces):
        directed_edges = Counter(
            (a, b) for face in faces for a, b in zip(face, (*face[1:], face[0]))
        )
        for (a, b), count in directed_edges.items():
            self.assertEqual(count, 1)
            self.assertEqual(directed_edges[b, a], 1)
        relative = verts - verts.mean(axis=0)
        volume = 0.0
        for face in faces:
            first, *others = relative[np.asarray(face) - 1]
            for a, b in zip(others, others[1:]):
                volume += first @ np.cross(a, b)
        self.assertGreater(volume, 0)

    def test_empty_mesh_and_add(self):
        mesh = MeshBuilder()
        self.assertEqual(mesh.stats(), (0, 0, 0))
        verts, faces, materials = self.export(mesh)
        self.assertEqual((verts.shape, faces, materials), ((0, 3), [], []))

        input_verts = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0]])
        mesh.add(input_verts, iter([(np.int32(0), 1, 2)]), mat_id=2)
        input_verts.fill(10)
        verts, faces, materials = self.export(mesh)
        self.assertEqual(mesh.stats(), (1, 1, 3))
        np.testing.assert_array_equal(verts[1], [1, 0, 0])
        self.assertEqual((faces, materials), ([(1, 2, 3)], ["mat_2"]))

    def test_box_bounds_and_mirrored_winding(self):
        mesh = MeshBuilder()
        mesh.box((2, 4, 6), T(10, -2, 3) @ S(-1, 1, 1))
        self.assertEqual(mesh.stats(), (1, 12, 8))
        verts, faces, _ = self.export(mesh)
        np.testing.assert_array_equal(verts.min(axis=0), [9, -4, 0])
        np.testing.assert_array_equal(verts.max(axis=0), [11, 0, 6])
        self.assert_closed_outward(verts, faces)

    def test_cylinder_counts_and_radius(self):
        mesh = MeshBuilder()
        mesh.cylinder(2, 6, seg=8)
        self.assertEqual(mesh.stats(), (1, 28, 16))
        verts, faces, _ = self.export(mesh)
        np.testing.assert_allclose(np.linalg.norm(verts[:, :2], axis=1), 2)
        np.testing.assert_array_equal(np.unique(verts[:, 2]), [-3, 3])
        self.assert_closed_outward(verts, faces)

    def test_tube_end_caps_follow_arbitrary_axis(self):
        mesh = MeshBuilder()
        p0 = np.array([5, -2, 1])
        p1 = np.array([3, 4, 9])
        mesh.tube(p0, p1, 0.25, seg=10)
        verts, faces, _ = self.export(mesh)
        self.assertEqual(mesh.stats(), (1, 36, 20))
        for ring, center in ((verts[:10], p0), (verts[10:], p1)):
            np.testing.assert_allclose(ring.mean(axis=0), center, atol=1e-12)
            np.testing.assert_allclose(np.linalg.norm(ring - center, axis=1), 0.25)
            np.testing.assert_allclose((ring - center) @ (p1 - p0), 0, atol=1e-12)
        self.assert_closed_outward(verts, faces)

    def test_torus_wrap_and_surface(self):
        mesh = MeshBuilder()
        mesh.torus(3, 0.5, T(2, 0, 0), seg_major=7, seg_minor=5)
        verts, faces, _ = self.export(mesh)
        self.assertEqual(mesh.stats(), (1, 70, 35))
        radius = np.hypot(verts[:, 0] - 2, verts[:, 1])
        np.testing.assert_allclose(np.hypot(radius - 3, verts[:, 2]), 0.5)
        self.assert_closed_outward(verts, faces)

    def test_prism_accepts_clockwise_concave_contour(self):
        mesh = MeshBuilder()
        contour = [(0, 0), (2, 0), (2, 2), (1, 0.5), (0, 2)]
        mesh.prism(contour[::-1], 2)
        verts, faces, _ = self.export(mesh)
        self.assertEqual(mesh.stats(), (1, 16, 10))
        self.assertEqual([len(face) for face in faces], [5, 5, 4, 4, 4, 4, 4])
        self.assert_closed_outward(verts, faces)

    def test_truss_parts_and_coverage(self):
        mesh = MeshBuilder()
        box_truss(mesh, (0, 0, 1), (0, 0, 5), width=2, height=4, bays=3)
        self.assertEqual(mesh.stats(), (32, 32 * 44, 32 * 24))
        verts, _, _ = self.export(mesh)
        np.testing.assert_allclose(verts[:24].mean(axis=0), [-1, -2, 3])
        self.assertLess(verts[:, 2].min(), 1)
        self.assertGreater(verts[:, 2].max(), 5)

    def test_gear_radii_and_tooth_count(self):
        mesh = MeshBuilder()
        spur_gear(mesh, T(0, 0, 1), radius=2, thickness=0.5, teeth=8, mat_id=3)
        verts, faces, materials = self.export(mesh)
        self.assertEqual(mesh.stats(), (1, 124, 64))
        radii = np.linalg.norm(verts[:32, :2], axis=1)
        np.testing.assert_allclose(radii.reshape(-1, 4), np.tile([1.64, 2, 2, 1.64], (8, 1)))
        np.testing.assert_array_equal(np.unique(verts[:, 2]), [0.75, 1.25])
        self.assertEqual(materials, ["mat_3"])
        self.assert_closed_outward(verts, faces)

    def test_invalid_geometry_leaves_builder_unchanged(self):
        mesh = MeshBuilder()
        mesh.box(1)
        verts = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
        for call in [
            lambda: mesh.add(verts, [(0, 1, 2), (0, 1, 3)]),
            lambda: mesh.add(verts, [(0, 1, -1)]),
            lambda: mesh.add(verts, [(0, 1, 1)]),
            lambda: mesh.add(verts, []),
            lambda: mesh.add(verts, [(0, 1, 2)], mat_id=-1),
            lambda: mesh.box((0, 1, 2)),
            lambda: mesh.box(1, np.eye(3)),
            lambda: mesh.box(1, S(0, 2, 3)),
            lambda: mesh.cylinder(1, 1, seg=2),
            lambda: mesh.torus(1, 1),
            lambda: mesh.prism([(0, 0), (1, 0), (2, 0)], 1),
            lambda: mesh.prism([(0, 0), (1, 0), (0, 0)], 1),
            lambda: box_truss(mesh, (0, 0, 0), (0, 0, 1), 1, 1, bays=0),
            lambda: spur_gear(mesh, None, 1, 1, teeth=2),
        ]:
            with self.assertRaises(ValueError):
                call()
            self.assertEqual(mesh.stats(), (1, 12, 8))

    def test_obj_shared_vertex_indices_and_material_runs(self):
        mesh = MeshBuilder()
        for i, mat_id in enumerate((0, 1, 1, 0)):
            mesh.box(1, T(i * 2, 0, 0), mat_id=mat_id)
        verts, faces, materials = self.export(mesh, {1: "metal"})
        self.assertEqual((len(verts), len(faces)), (32, 24))
        self.assertEqual(materials, ["mat_0", "metal", "mat_0"])
        for i in range(4):
            used = {j for face in faces[i * 6:(i + 1) * 6] for j in face}
            self.assertEqual(used, set(range(i * 8 + 1, i * 8 + 9)))
        self.assertEqual(self.export(mesh, ["stone", "steel"])[2], ["stone", "steel", "stone"])
        invalid = self.work / "invalid.obj"
        with self.assertRaises(ValueError):
            mesh.to_obj(invalid, {1: "bad\nname"})
        self.assertFalse(invalid.exists())

    def test_blender_adapter_material_slots_and_link(self):
        mesh = MeshBuilder()
        mesh.box(1)
        mesh.box(1, T(2, 0, 0), mat_id=2)
        bpy = MagicMock()
        blender_mesh = bpy.data.meshes.new.return_value
        collection = MagicMock()
        materials = [object(), object(), object()]
        with patch.dict(sys.modules, {"bpy": bpy}):
            with self.assertRaises(ValueError):
                mesh.to_blender("Rig", collection, materials[:2])
            bpy.data.meshes.new.assert_not_called()
            obj = mesh.to_blender("Rig", collection, materials)
        verts, edges, faces = blender_mesh.from_pydata.call_args.args
        self.assertEqual((verts.shape, edges, len(faces)), ((16, 3), [], 12))
        self.assertEqual([call.args[0] for call in blender_mesh.materials.append.call_args_list], materials)
        prop, values = blender_mesh.polygons.foreach_set.call_args.args
        self.assertEqual(prop, "material_index")
        np.testing.assert_array_equal(values, [0] * 6 + [2] * 6)
        collection.objects.link.assert_called_once_with(obj)

    def test_seeded_demo_is_reproducible(self):
        mesh = build_demo(41)
        first = mesh.to_obj(self.work / "first.obj").read_bytes()
        same = build_demo(41)
        different = build_demo(42)
        self.assertEqual(first, same.to_obj(self.work / "same.obj").read_bytes())
        self.assertNotEqual(first, different.to_obj(self.work / "different.obj").read_bytes())
        self.assertEqual(mesh.stats(), different.stats())

    def test_demo_cli_from_another_working_directory(self):
        result = self.run_script("mesh_builder.py", "--demo-out", "rig.obj")
        self.assertEqual(result.returncode, 0, result.stderr)
        verts, faces, materials = read_obj(self.work / "rig.obj")
        parts, tris, vertex_count = build_demo().stats()
        self.assertEqual(result.stdout.strip(), f"parts={parts} tris={tris} verts={vertex_count}")
        self.assertEqual(len(verts), vertex_count)
        self.assertEqual(sum(len(face) - 2 for face in faces), tris)
        self.assertTrue(all(1 <= i <= len(verts) for face in faces for i in face))
        self.assertEqual(set(materials), {"ring", "structure", "detail"})


class AnchorSheetTests(FileTestCase):
    def test_api_horizontal_order_and_mixed_aspect_ratios(self):
        frames = [Image.new("RGB", (8, 4), "red"), Image.new("RGB", (4, 8), "blue")]
        sheet = make_anchor_sheet(frames, gap=2)
        self.assertEqual((sheet.mode, sheet.size), ("RGB", (22, 12)))
        self.assertEqual(sheet.getpixel((2, 4)), (255, 0, 0))
        self.assertEqual(sheet.getpixel((14, 2)), (0, 0, 255))
        self.assertEqual(sheet.getpixel((2, 2)), CELL_BACKGROUND)
        self.assertEqual([frame.size for frame in frames], [(8, 4), (4, 8)])

    def test_api_grid_labels_frame_tag_and_alpha(self):
        frames = [Image.new("RGBA", (80, 30), color) for color in (
            (255, 0, 0, 255), (0, 255, 0, 128), (0, 0, 255, 255),
        )]
        sheet = make_anchor_sheet(
            frames, ["V4", "V17", "V45"], frame_tag="f200",
            columns=2, cell_size=(40, 30), gap=2,
        )
        pixels = rgb_colors(sheet)
        for color in (LABEL_COLOR, TAG_COLOR):
            # Font antialiasing can leave no completely opaque text pixels.
            self.assertTrue(any(
                max(abs(int(channel) - target) for channel, target in zip(pixel, color)) <= 12
                for pixel in pixels
            ))
        self.assertNotIn((0, 255, 0), pixels)
        self.assertIn(tuple(round((b * 127 + c * 128) / 255) for b, c in zip(
            CELL_BACKGROUND, (0, 255, 0),
        )), pixels)
        self.assertEqual(sheet.width, 86)
        self.assertIn((255, 0, 0), rgb_colors(sheet.crop((0, 0, 43, sheet.height // 2))))
        self.assertIn((0, 0, 255), rgb_colors(sheet.crop((0, sheet.height // 2, 43, sheet.height))))

    def test_invalid_sheet_arguments(self):
        frame = Image.new("RGB", (4, 4))
        with self.assertRaises(ValueError):
            make_anchor_sheet([])
        for kwargs in ({"labels": []}, {"columns": 0}, {"cell_size": (0, 1)},
                       {"gap": -1}, {"frame_tag": "two\nlines"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                make_anchor_sheet([frame], **kwargs)

    def test_cli_png_and_jpeg_inputs_grid_output(self):
        Image.new("RGB", (64, 32), "red").save(self.work / "v4.png")
        Image.new("RGB", (32, 64), "blue").save(self.work / "v17.jpg")
        result = self.run_script(
            "anchor_sheet.py", "v4.png", "v17.jpg", "--out", "sheet.png",
            "--labels", "V4", "V17", "--frame-tag", "f200", "--columns", 1,
            "--cell-size", 48, 48,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        expected = make_anchor_sheet(
            [self.work / "v4.png", self.work / "v17.jpg"], ["V4", "V17"],
            frame_tag="f200", columns=1, cell_size=(48, 48),
        )
        with Image.open(self.work / "sheet.png") as sheet:
            self.assertEqual(sheet.format, "PNG")
            self.assertGreater(sheet.height, sheet.width)
            np.testing.assert_array_equal(sheet, expected)

    def test_cli_label_count_error(self):
        Image.new("RGB", (16, 16)).save(self.work / "frame.png")
        result = self.run_script(
            "anchor_sheet.py", "frame.png", "--out", "sheet.png", "--labels", "A", "B",
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("number of labels", result.stderr)
        self.assertFalse((self.work / "sheet.png").exists())


if __name__ == "__main__":
    unittest.main()
