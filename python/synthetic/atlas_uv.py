# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""UV convention used by grtmesh's synthetic experiment (vertical atlas)."""

from pathlib import Path


def obj_convention(path: Path, requested: str | None = None) -> str:
    """Read the exporter tag. An untagged OBJ may use either convention."""
    with path.open("rb") as stream:
        for line in stream:
            if line.startswith((b"v ", b"vt ", b"f ")):
                break
            if line.startswith(b"# grtmesh_uv "):
                if line.strip() != b"# grtmesh_uv texel-center":
                    raise ValueError(f"{path}: unknown grtmesh UV convention")
                if requested == "legacy":
                    raise ValueError(f"{path}: a texel-center OBJ cannot be read as legacy")
                return "texel-center"
    if requested is None:
        raise ValueError(f"{path}: untagged OBJ. Regenerate with the current app or specify "
                         "--uv-convention legacy or --uv-convention texel-center.")
    return requested


def check_cached_meshes(mesh_dir: Path, render_dir: Path, start: int, end: int) -> None:
    """Keep the experiment from silently reusing a legacy reconstruction."""
    for frame in range(start, end):
        path = mesh_dir / f"{frame:06d}.obj"
        if path.exists():
            try:
                obj_convention(path)
            except ValueError as exc:
                raise ValueError(f"{path}: incompatible mesh cache. Use a fresh --out directory.") from exc
    if (render_dir.is_dir() and not (render_dir / ".texel-center").exists()
            and any(render_dir.glob("*/*.png"))):
        raise ValueError(f"{render_dir}: unversioned renders. Use a fresh --out directory.")
