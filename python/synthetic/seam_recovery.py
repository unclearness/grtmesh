# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""How well the correction recovers the applied gains, measured at the seams.

    python python/synthetic/seam_recovery.py --dataset <dataset>/dance \
        --runs data_out/synthetic [--variant lum] [--json out.json]

The correction is relative. This diagnostic samples the saved UV midpoint
of each edge between two cameras in a vertical atlas. It excludes unassigned
and degenerate projections. The solver itself uses the original projections
and moves samples inward from the edge. The two measurements here are

  * the gain difference across the seam: applied (perturbation.json) vs
    recovered (negated field dump of the run), and
  * each camera's own gain at the seam: applied vs recovered.

The first is what removes the seams; the second also contains the level of
each camera, which the seams do not observe.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import make_figure as F
    from .atlas_uv import obj_convention
else:
    import make_figure as F
    from atlas_uv import obj_convention


def load_obj(path: Path):
    vt, faces = [], []
    with path.open() as f:
        for line in f:
            if line.startswith("vt "):
                vt.append([float(x) for x in line.split()[1:3]])
            elif line.startswith("f "):
                parts = [p.split("/") for p in line.split()[1:4]]
                faces.append([(int(a) - 1, int(b) - 1) for a, b, *_ in parts])
    return np.asarray(vt, dtype=np.float64).reshape(-1, 2), faces


def decode_uvs(vt, faces, width, height, n, convention):
    """Recover the vertical atlas band and image coordinates for each face."""
    tri = np.fromiter((t for face in faces for _, t in face), dtype=np.intp).reshape(-1, 3)
    atlas_y = (1.0 - vt[:, 1]) * height * n
    # Identify the band before subtracting the half texel. A single vertex
    # on the first row can round just below that row in an OBJ file.
    camera = np.floor(atlas_y[tri].mean(axis=1) / height).astype(np.intp)
    offset = 0.5 if convention == "texel-center" else 0.0
    px = vt[:, 0] * width - offset
    py = atlas_y - offset

    # Same projected double-area threshold as the CPU and CUDA solvers.
    # It also removes the (0, 0) sentinel and constant-UV propagated faces.
    a, b, c = tri.T
    area2 = np.abs((px[b] - px[a]) * (py[c] - py[a])
                   - (py[b] - py[a]) * (px[c] - px[a]))
    camera[(camera < 0) | (camera >= n) | (area2 < 1.0)] = -1
    return px, py, camera


def stats(applied: np.ndarray, recovered: np.ndarray) -> dict:
    varying = np.ptp(applied) > 0 and np.ptp(recovered) > 0
    energy = np.sum(applied ** 2)
    return {"pearson_r": float(np.corrcoef(applied, recovered)[0, 1]) if varying else None,
            "slope_recovered_over_applied": float(np.sum(applied * recovered) / energy) if energy else None,
            "mean_abs_applied": float(np.abs(applied).mean()),
            "mean_abs_error": float(np.abs(applied - recovered).mean())}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--variant", default="lum")
    p.add_argument("--uv-convention", choices=("legacy", "texel-center"),
                   help="Required for untagged OBJs. Use legacy for old vertical bands "
                        "and texel-center for untagged half-texel exports.")
    p.add_argument("--frames", type=int, nargs=3, default=[5, 151, 10], metavar=("START", "END", "STRIDE"))
    p.add_argument("--json", type=Path, default=None)
    args = p.parse_args()
    meta = json.loads((args.dataset / "cameras.json").read_text())
    run_info = args.runs / "eval.json"
    # Gain files are numbered from the first frame of the reconstruction.
    gain_start = meta["frames"][0]
    if run_info.is_file():
        gain_start = json.loads(run_info.read_text())["frames"][0]
    cams = {c["name"]: c for c in meta["cameras"]}
    params = json.loads((args.dataset / "perturbation.json").read_text())["cameras"]
    n = len(F.RECON)
    width, height = cams[F.RECON[0]]["width"], cams[F.RECON[0]]["height"]
    rows = []
    for frame in range(*args.frames):
        path = args.runs / args.variant / "mesh" / f"{frame:06d}.obj"
        try:
            convention = obj_convention(path, args.uv_convention)
        except ValueError as exc:
            p.error(str(exc))
        vt, faces = load_obj(path)
        dump = F.load_gain(args.runs / args.variant / "gain" / f"gain_{frame - gain_start:06d}.txt")
        gh, gw = dump.shape[1:3]
        px, py, face_cam = decode_uvs(vt, faces, width, height, n, convention)
        applied = [F.applied_grid(params[c], width, height, gw, gh) @ F.LUMA_BGR for c in F.RECON]
        recovered = [F.recovered_grid(dump, k) @ F.LUMA_BGR for k in range(n)]
        edges = {}
        for i, f in enumerate(faces):
            for (a, ta), (b, tb) in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
                edges.setdefault((min(a, b), max(a, b)), []).append((i, ta, tb))
        for incident in edges.values():
            if len(incident) != 2:
                continue
            (fa, a0, a1), (fb, b0, b1) = incident
            ka, kb = face_cam[fa], face_cam[fb]
            if ka < 0 or kb < 0 or ka == kb:
                continue
            cells = []
            for k, t0, t1 in ((ka, a0, a1), (kb, b0, b1)):
                x = 0.5 * (px[t0] + px[t1])
                y = 0.5 * (py[t0] + py[t1]) - k * height
                cells.append((int(np.clip(y / height * gh, 0, gh - 1)), int(np.clip(x / width * gw, 0, gw - 1))))
            (ya, xa), (yb, xb) = cells
            rows.append((applied[ka][ya, xa], applied[kb][yb, xb],
                         recovered[ka][ya, xa], recovered[kb][yb, xb]))
    differences = per_camera = None
    if rows:
        # Count each edge once and include both cameras regardless of face order.
        a, b, ra, rb = np.asarray(rows).T
        differences = stats(a - b, ra - rb)
        per_camera = stats(np.concatenate((a, b)), np.concatenate((ra, rb)))
    out = {"variant": args.variant, "frames": args.frames, "seam_edges": len(rows),
           "difference_across_seam": differences, "per_camera_gain_at_seam": per_camera}
    report = json.dumps(out, indent=2, allow_nan=False)
    print(report)
    if args.json:
        args.json.write_text(report)


if __name__ == "__main__":
    main()
