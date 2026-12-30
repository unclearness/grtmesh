# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Per-frame synchronization checks shared by Panoptic image consumers."""

from __future__ import annotations

import json
from pathlib import Path


def accepted_kinects(frame_dir: Path) -> set[int] | None:
    """Return successful IDs, or None for a legacy export without metadata."""
    path = frame_dir / "meta.json"
    if not path.exists():
        return None
    meta = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(meta, dict) or not isinstance(meta.get("picks"), list):
        raise ValueError(f"{path}: expected a picks array")
    if "hd_index_0based" in meta and frame_dir.name.startswith("hd_"):
        if meta["hd_index_0based"] != int(frame_dir.name[3:]):
            raise ValueError(f"{path}: HD frame number mismatch")
    accepted = set()
    seen = set()
    for pick in meta["picks"]:
        kid = pick.get("kinect_id") if isinstance(pick, dict) else None
        if type(kid) is not int or kid in seen:
            raise ValueError(f"{path}: invalid or duplicate Kinect ID {kid}")
        seen.add(kid)
        if pick.get("ok") is True:
            accepted.add(kid)
    return accepted


def require_accepted(frame_dir: Path, kid: int) -> bool:
    """Reject invalid picks and return whether the frame has a sync record."""
    accepted = accepted_kinects(frame_dir)
    if accepted is not None and kid not in accepted:
        raise FileNotFoundError(f"{frame_dir / 'meta.json'}: no accepted pair for Kinect {kid}")
    return accepted is not None


def find_paths_in_frame(frame_dir: Path, kid: int) -> tuple[Path, Path]:
    """Resolve a raw RGB-D pair for the Open3D and nvblox baselines."""
    recorded = require_accepted(frame_dir, kid)
    prefix = f"k{kid:02d}"
    color = frame_dir / f"{prefix}_rgb.jpg"
    depth = frame_dir / f"{prefix}_depth.png"
    if color.is_file() and depth.is_file():
        return color, depth
    if recorded:
        raise FileNotFoundError(f"Missing exported RGB-D pair for {prefix} in {frame_dir}")

    # Older layouts support alternative names. Never use a derived GT image
    # or a staging file in place of a missing source.
    for c, d in ((color.with_suffix(".png"), depth),
                 (frame_dir / f"{prefix}.rgb.jpg", frame_dir / f"{prefix}.depth.png")):
        if c.is_file() and d.is_file():
            return c, d

    def matches(patterns):
        return sorted(p for pattern in patterns for p in frame_dir.glob(f"*{prefix}*{pattern}")
                      if p.is_file() and ".undist." not in p.name and ".tmp." not in p.name)

    colors = matches(("rgb*.jpg", "rgb*.png", "color*.jpg", "color*.png"))
    depths = matches(("depth*.png", "depth*.tif"))
    if not colors or not depths:
        raise FileNotFoundError(f"Missing RGB-D pair for {prefix} in {frame_dir}")
    return colors[0], depths[0]
