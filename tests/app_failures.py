# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Exercise failure paths through the sample apps with a tiny RGB-D sequence."""

import csv
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import zlib


def png(rgb):
    """Create a constant 64x64 RGB8 or 16-bit depth PNG using the standard library."""
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data)))

    header = struct.pack(">IIBBBBB", 64, 64, 8 if rgb else 16, 2 if rgb else 0, 0, 0, 0)
    pixel = bytes((20, 40, 60)) if rgb else struct.pack(">H", 1000)
    rows = (b"\0" + pixel * 64) * 64
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def check(root, name, args, reason, completed=(), blocked=None, expected_code=1):
    out = root / name
    if blocked:
        # A directory with the target filename also blocks privileged writers.
        (out / blocked).mkdir(parents=True)
    command = [str(out) if x is None else str(x) for x in args]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log = result.stdout.decode(errors="replace")
    if result.returncode != expected_code or reason not in log:
        raise AssertionError(f"{name} exited {result.returncode}\n{log}")
    saved = sorted(int(p.stem) for p in out.glob("*mesh/*.obj") if p.is_file())
    timed = []
    for path in out.glob("*.csv"):
        with path.open(newline="") as file:
            timed.extend(int(row["frame"]) for row in csv.DictReader(file))
    if saved != list(completed) or timed != saved:
        raise AssertionError(f"{name} saved {saved}, timed {timed}\n{log}")


def run(root, cmu, multiview):
    for key in ("NUM_KINECTS", "VOXEL_SCALE", "OCCLUSION_TH_SCALE", "CC_DUMP_GAIN_DIR"):
        os.environ.pop(key, None)
    identity = [[int(i == j) for i in range(4)] for j in range(4)]
    k = [[60, 0, 32], [0, 60, 32], [0, 0, 1]]
    sensor = dict(K_color=k, K_depth=k, color_width=64, color_height=64,
                  depth_width=64, depth_height=64, distCoeffs_color=[],
                  distCoeffs_depth=[], M_world2sensor=identity, M_color=identity,
                  M_depth=identity)
    (root / "kcalibration_test.json").write_text(json.dumps({"sensors": [sensor] * 3}))
    for frame, cameras in enumerate(((1, 2), (1, 3)), 1):
        folder = root / "seq" / "frames" / f"hd_{frame:08d}"
        folder.mkdir(parents=True)
        for cam in cameras:
            # imread detects the image format from the file signature.
            (folder / f"k{cam:02d}_rgb.jpg").write_bytes(png(True))
            (folder / f"k{cam:02d}_depth.png").write_bytes(png(False))

    base = [cmu, root, "seq", root, None, "--plain", "--start-frame", 1]
    check(root, "empty", base + ["--end-frame", 1, "--preload"], "No frames")
    check(root, "swap", base + ["--end-frame", 3], "k03_rgb.jpg")
    # Skip whole HD frames only when explicitly requested. Frame 1 lacks
    # Kinect 3. Frame 2 lacks Kinect 2. Preserve the original output IDs.
    skip = base + ["--end-frame", 3, "--preload", "--skip-frames"]
    check(root, "skip_head", skip + ["1-1", "--kinect-ids", "1,3"],
          "Skipping explicitly excluded HD frame 1", (2,), expected_code=0)
    check(root, "skip_tail", skip + ["2-2", "--kinect-ids", "1,2", "--serial"],
          "Skipping explicitly excluded HD frame 2", (1,), expected_code=0)
    check(root, "skip_all", skip + ["1-2"], "No frames left")
    check(root, "skip_invalid", skip + ["2-1"], "Expected --skip-frames")
    check(root, "skip_unlisted", skip + ["1-1"], "k02_rgb.jpg")
    for mode, option in (("cpu", []), ("gpu", ["--preload"])):
        args = base + ["--kinect-ids", "1,2", "--end-frame", 3, "--preprocess", mode]
        check(root, mode, args + option, "k02_rgb.jpg", (1,))
    check(root, "obj", base + ["--kinect-ids", "1"], "Mesh export failed",
          blocked="seqmesh/000001.obj")
    # The preprocessing worker is not joined yet when this export fails.
    cloud = base + ["--kinect-ids", "1", "--end-frame", 3, "--save-point-cloud"]
    check(root, "cloud", cloud, "Point cloud export failed", blocked="seqpc.ply")
    # Only a textured run writes an atlas.
    textured = [x for x in base if x != "--plain"]
    check(root, "jpg", textured + ["--kinect-ids", "1"], "Mesh export failed",
          blocked="seqmesh/000001.jpg")
    check(root, "uv", textured + ["--kinect-ids", "1"], "Kinect ids", (1,), expected_code=0)
    obj = (root / "uv/seqmesh/000001.obj").read_text().splitlines()
    if "# grtmesh_uv texel-center" not in obj or not any(line.startswith("vt ") for line in obj):
        raise AssertionError("missing texel-center UV declaration or coordinates")

    # The missing HD frame 3 lies between two retained stride samples.
    folder = root / "seq" / "frames" / "hd_00000005"
    folder.mkdir()
    (folder / "k01_rgb.jpg").write_bytes(png(True))
    (folder / "k01_depth.png").write_bytes(png(False))
    gap = base + ["--kinect-ids", "1", "--end-frame", 6, "--frame-stride", 2,
                  "--skip-frames", "3-3"]
    check(root, "gap", gap + ["--preload"], "Skipping explicitly excluded HD frame 3",
          (1, 5), expected_code=0)
    check(root, "gap_serial", gap + ["--serial"], "Skipping explicitly excluded HD frame 3",
          (1, 5), expected_code=0)

    # Frame 2 still has both image pairs. Match picks by ID, not list order.
    meta = root / "seq" / "frames" / "hd_00000002" / "meta.json"
    selected = base + ["--kinect-ids", "1", "--end-frame", 3]
    good = dict(kinect_id=3, ok=True, reason="OK")
    bad = dict(kinect_id=1, ok=False, reason="Depth read failed")
    meta.write_text(json.dumps({"picks": [good, bad]}))
    check(root, "meta_failed", selected + ["--preload"], "meta.json", (1,))
    check(root, "meta_skip", selected + ["--skip-frames", "2-2"],
          "Skipping explicitly excluded HD frame 2", (1,), expected_code=0)
    meta.write_text(json.dumps({"picks": [good]}))
    check(root, "meta_missing", selected, "meta.json", (1,))
    meta.write_text(json.dumps({"picks": [dict(bad, kinect_id=3), dict(good, kinect_id=1)]}))
    check(root, "meta_unselected", selected, "Kinect ids", (1, 2), expected_code=0)
    meta.write_text(json.dumps({"picks": [dict(good, kinect_id=1)] * 2}))
    check(root, "meta_duplicate", selected, "meta.json", (1,))
    meta.write_text(json.dumps({"hd_index_0based": 1, "picks": [dict(good, kinect_id=1)]}))
    check(root, "meta_frame", selected, "meta.json", (1,))
    meta.write_text("{")
    check(root, "meta_invalid", selected, "meta.json", (1,))

    camera = dict(name="cam", width=64, height=64, fx=60, fy=60,
                  cx=32, cy=32, camera_to_world=identity)
    bounds = {"min": [-0.6, -0.6, 0.5], "max": [0.6, 0.6, 1.5]}
    (root / "cameras.json").write_text(json.dumps({"cameras": [camera], "bounds": bounds}))
    folder = root / "frames" / "1"
    folder.mkdir(parents=True)
    (folder / "cam_color.png").write_bytes(png(True))
    (folder / "cam_depth.png").write_bytes(png(False))
    check(root, "mtl", [multiview, root, None], "Mesh export failed",
          blocked="mesh/000001.mtl")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        run(Path(directory), *sys.argv[1:])
