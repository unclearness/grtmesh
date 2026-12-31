# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Regression checks for synthetic seam recovery and reusable OBJ output."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

SYNTHETIC = Path(__file__).resolve().parents[1] / "python" / "synthetic"
sys.path.insert(0, str(SYNTHETIC))
import atlas_uv
import make_figure
import seam_recovery


class AtlasUvTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.mesh = self.root / "lum" / "mesh"
        self.mesh.mkdir(parents=True)
        self.obj = self.mesh / "000001.obj"

    def test_band_before_half_texel_subtraction(self):
        # Row zero of the second camera rounds just below 480 after the
        # inverse half-texel shift, even in a nine-digit float round trip.
        faces = [[(0, 0), (1, 1), (2, 2)]]
        for v in (0.799792, 0.799791694):
            vt = np.array([[0.2, v], [0.3, v], [0.2, 0.79]])
            _, y, camera = seam_recovery.decode_uvs(vt, faces, 640, 480, 5, "texel-center")
            self.assertLess(y[0], 480)
            self.assertEqual(camera[0], 1)

    def test_legacy_coordinates_and_cache(self):
        self.obj.write_text("vt 0.15625 0.799896 0\n")
        with self.assertRaisesRegex(ValueError, "untagged"):
            atlas_uv.obj_convention(self.obj)
        render = self.root / "render"
        with self.assertRaisesRegex(ValueError, "fresh --out"):
            atlas_uv.check_cached_meshes(self.mesh, render, 1, 2)
        mode = atlas_uv.obj_convention(self.obj, "legacy")
        vt = np.array([[0.15625, 0.799896], [0.2, 0.79], [0.18, 0.78]])
        x, y, camera = seam_recovery.decode_uvs(vt, [[(0, 0), (1, 1), (2, 2)]],
                                                640, 480, 5, mode)
        self.assertEqual(camera[0], 1)
        self.assertEqual(x[0], 100)
        self.assertAlmostEqual(y[0] - 480, 0.2496)
        self.obj.write_text("mtllib test.mtl\n# grtmesh_uv texel-center\n")
        with self.assertRaisesRegex(ValueError, "legacy"):
            atlas_uv.obj_convention(self.obj, "legacy")
        (render / "cam01").mkdir(parents=True)
        (render / "cam01/000001.png").touch()
        with self.assertRaisesRegex(ValueError, "unversioned renders"):
            atlas_uv.check_cached_meshes(self.mesh, render, 1, 2)
        (render / ".texel-center").touch()
        atlas_uv.check_cached_meshes(self.mesh, render, 1, 2)

    def test_valid_unassigned_and_propagated_seams(self):
        cameras = [dict(name=n, width=640, height=480) for n in make_figure.RECON]
        params = {n: dict(e=0.01 * i, a=0, b=0, t=0, m=0)
                  for i, n in enumerate(make_figure.RECON)}
        (self.root / "cameras.json").write_text(json.dumps(dict(cameras=cameras, frames=[0, 1])))
        (self.root / "eval.json").write_text(json.dumps({"frames": [1, 2, 1]}))
        (self.root / "perturbation.json").write_text(json.dumps(dict(cameras=params)))
        gain = self.root / "lum/gain"
        gain.mkdir()
        (gain / "gain_000000.txt").write_text("5 1 1 1 1\n0\n-.03\n-.02\n-.03\n-.04\n")
        for v, count in [("valid", 1), ("reverse", 1), ("unassigned", 0), ("propagated", 0)]:
            uv = [(0.2, 0.91), (0.3, 0.91), (0.2, 0.90)]
            if v == "unassigned":
                uv += [(0, 0)] * 3
            elif v == "propagated":
                uv += [(0.2, 0.76)] * 3
            else:
                uv += [(0.2, 0.799792), (0.3, 0.799792), (0.2, 0.79)]
            faces = ["f 1/1 2/2 3/3\n", "f 2/4 1/5 4/6\n"]
            if v == "reverse":
                faces.reverse()
            self.obj.write_text("# grtmesh_uv texel-center\n" +
                                "".join(f"vt {x} {y} 0\n" for x, y in uv) + "".join(faces))
            result = subprocess.run([sys.executable, "-B", SYNTHETIC / "seam_recovery.py",
                                     "--dataset", self.root, "--runs", self.root,
                                     "--frames", "1", "2", "1"], check=True,
                                    capture_output=True, text=True)
            report = json.loads(result.stdout)
            self.assertEqual(report["seam_edges"], count)
            if count:
                self.assertAlmostEqual(report["difference_across_seam"]["mean_abs_error"], .02)
                self.assertAlmostEqual(report["per_camera_gain_at_seam"]["mean_abs_error"], .01)
            else:
                self.assertIsNone(report["difference_across_seam"])

    def test_gain_palette(self):
        colors = make_figure.log_gain_rgb(np.array([-2, -1, 0, 1, 2]), 1)
        np.testing.assert_array_equal(colors, [[80, 150, 179], [80, 150, 179],
                                               [248, 248, 247], [217, 122, 89],
                                               [217, 122, 89]])
        with self.assertRaises(ValueError):
            make_figure.log_gain_rgb(np.zeros(1), 0)


if __name__ == "__main__":
    unittest.main()
