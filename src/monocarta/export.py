"""Saves the finished map: point clouds as PLY, and a description of the run as JSON."""

import json
import subprocess
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from monocarta.cloud import CleanupConfig, clean_cloud, scene_size
from monocarta.map import SlamMap
from monocarta.mesh import Mesh
from monocarta.system import Slam

CAMERA_SOURCES = ("calibrated", "estimated", "guessed", "unknown")
COORDINATES = (
    "right-handed; the world frame starts as the camera of the first keyframe: x right, y down, "
    "z forward. trajectory.txt holds camera-to-world poses in the same frame."
)
SCALE = "arbitrary: one camera cannot measure size, so lengths have no unit"

Cloud = tuple[np.ndarray, np.ndarray]  # points (N, 3) and RGB colors (N, 3) uint8


def write_ply(
    path: Path, points: np.ndarray, colors: np.ndarray, faces: np.ndarray | None = None
) -> None:
    """Write a binary PLY file with float32 positions, 8-bit RGB colors and optional triangles."""
    points, colors = np.asarray(points), np.asarray(colors)
    if points.ndim != 2 or points.shape[1] != 3 or colors.shape != points.shape:
        raise ValueError(f"expected (N, 3) arrays, got {points.shape} and {colors.shape}")
    vertices = np.empty(
        len(points),
        dtype=[(n, "<f4") for n in "xyz"] + [(n, "u1") for n in ("red", "green", "blue")],
    )
    for column, name in enumerate("xyz"):
        vertices[name] = points[:, column]
    for column, name in enumerate(("red", "green", "blue")):
        vertices[name] = colors[:, column]
    header = [
        "ply",
        "format binary_little_endian 1.0",
        "comment Monocarta; the scale is arbitrary",
        f"element vertex {len(points)}",
        *[f"property float {n}" for n in "xyz"],
        *[f"property uchar {n}" for n in ("red", "green", "blue")],
    ]
    if faces is not None:
        header += [f"element face {len(faces)}", "property list uchar int vertex_indices"]
    header.append("end_header")
    with open(path, "wb") as file:
        file.write(("\n".join(header) + "\n").encode("ascii"))
        file.write(vertices.tobytes())
        if faces is not None:
            triangles = np.empty(len(faces), dtype=[("count", "u1"), ("rows", "<i4", 3)])
            triangles["count"], triangles["rows"] = 3, faces
            file.write(triangles.tobytes())


def map_cloud(slam_map: SlamMap) -> Cloud:
    """The points used for tracking, and their colors."""
    good = slam_map.alive & np.all(np.isfinite(slam_map.positions), axis=1)
    return slam_map.positions[good].copy(), slam_map.colors[good].copy()


def export_results(
    folder: Path,
    slam: Slam,
    config: dict[str, Any],
    detailed: Cloud | None = None,
    cleanup: CleanupConfig | None = None,
    dropped_frames: int | None = None,
    mesh: Mesh | None = None,
) -> dict[str, Any]:
    """Write map.ply, detailed.ply and mesh.ply if given, cleaned copies, and metadata.json.

    `dropped_frames` counts the images of a live camera that came too fast to be processed.
    Returns the metadata. A cloud without points is not written.
    """
    cleanup = cleanup or CleanupConfig()
    folder.mkdir(parents=True, exist_ok=True)
    clouds = {"map": map_cloud(slam.map)}
    if detailed is not None:
        clouds["detailed"] = detailed
    described = {
        name: _export_cloud(folder, name, cloud, cleanup) for name, cloud in clouds.items()
    }
    metadata = describe_run(slam, config)
    if dropped_frames is not None:
        metadata["frames"]["dropped"] = dropped_frames
    metadata["clouds"] = described
    if mesh is not None:
        has_faces = len(mesh.faces) > 0
        if has_faces:
            write_ply(folder / "mesh.ply", mesh.vertices, mesh.colors, mesh.faces)
        metadata["mesh"] = {
            "file": "mesh.ply" if has_faces else None,
            "vertices": len(mesh.vertices),
            "faces": len(mesh.faces),
        }
    metadata["cleanup"] = {"enabled": cleanup.enabled, **asdict(cleanup)}
    text = json.dumps(metadata, indent=2, default=str)
    (folder / "metadata.json").write_text(text + "\n", encoding="utf-8")
    return metadata


def _export_cloud(folder: Path, name: str, cloud: Cloud, cleanup: CleanupConfig) -> dict[str, Any]:
    points, colors = cloud
    described: dict[str, Any] = {"points": len(points), "file": None}
    if len(points) == 0:
        return described
    described["file"] = f"{name}.ply"
    described["scene_size"] = scene_size(points)
    write_ply(folder / described["file"], points, colors)
    if cleanup.enabled:
        result = clean_cloud(points, colors, cleanup)
        file = f"{name}_cleaned.ply"
        write_ply(folder / file, result.points, result.colors)
        described["cleaned"] = {
            "points": len(result.points),
            "file": file,
            "removed": result.removed,
        }
    return described


def describe_run(slam: Slam, config: dict[str, Any]) -> dict[str, Any]:
    """Everything needed to understand or repeat a run, apart from the clouds."""
    tracked, total = len(slam.trajectory().timestamps), len(slam.records)
    return {
        "program": "monocarta",
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        **_git_state(),
        "frontend": config.get("frontend", {}).get("type", "orb"),
        "seed": config.get("seed", 0),
        "frames": {
            "total": total,
            "tracked": tracked,
            "tracked_percent": round(100 * tracked / total, 2) if total else 0.0,
        },
        "keyframes": len(slam.map.keyframes),
        "loops_closed": len(slam.loop_closer.closed),
        "maps_left_out": len(slam.maps) - 1,  # never connected to the exported one
        "camera": {"source": camera_source(config), **asdict(slam.camera)},
        "coordinates": COORDINATES,
        "scale": SCALE,
        "config": config,
    }


def camera_source(config: dict[str, Any]) -> str:
    """Where the camera values come from, as stated by the config."""
    source = config.get("camera_source", "unknown")
    if source not in CAMERA_SOURCES:
        raise ValueError(f"camera_source must be one of {CAMERA_SOURCES}, got {source!r}")
    return source


def _git_state() -> dict[str, Any]:
    """The commit of the program, and whether the code was changed since. None if unknown."""

    def git(*arguments: str) -> str | None:
        folder = Path(__file__).resolve().parent
        try:
            command = ["git", "-C", str(folder), *arguments]
            done = subprocess.run(command, capture_output=True, text=True, check=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip()

    # An installed copy may lie inside some unrelated repository, which does not track this file.
    if git("ls-files", "--error-unmatch", Path(__file__).name) is None:
        return {"commit": None, "code_changed": None}
    changes = git("status", "--porcelain", "--untracked-files=no")
    return {
        "commit": git("rev-parse", "HEAD"),
        "code_changed": None if changes is None else changes != "",
    }
