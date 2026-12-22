"""Optional clean-up of exported point clouds. It works on copies and never changes the map."""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class CleanupConfig:
    """Which filters to run; None switches a filter off. All are off by default.

    A monocular map has no unit, so lengths are fractions of the scene size.
    """

    outlier_std: float | None = None  # drop points this many deviations further from neighbours
    outlier_neighbours: int = 16
    radius: float | None = None  # drop points with too few neighbours within this distance
    radius_neighbours: int = 4
    voxel: float | None = None  # average the points in cubes of this side length

    def __post_init__(self) -> None:
        for name in ("outlier_std", "radius", "voxel"):
            value = getattr(self, name)
            if value is not None and not value > 0:
                raise ValueError(f"{name} must be positive, got {value}")

    @property
    def enabled(self) -> bool:
        """Whether any filter is on."""
        return any(v is not None for v in (self.outlier_std, self.radius, self.voxel))


@dataclass(frozen=True)
class CleanupResult:
    """The cleaned cloud, and how many points each filter that ran has removed."""

    points: np.ndarray  # (N, 3)
    colors: np.ndarray  # (N, 3) RGB uint8
    removed: dict[str, int] = field(default_factory=dict)


def scene_size(points: np.ndarray) -> float:
    """Median distance of the points (N, 3) from their middle. A few far points do not matter."""
    if len(points) == 0:
        return 0.0
    return float(np.median(np.linalg.norm(points - np.median(points, axis=0), axis=1)))


def clean_cloud(points: np.ndarray, colors: np.ndarray, config: CleanupConfig) -> CleanupResult:
    """Run the chosen filters in a fixed order: outliers, radius, voxels."""
    size = scene_size(points)  # measured once, so that one filter does not change the next
    removed: dict[str, int] = {}

    def run(name: str, reduce: Callable[[], tuple[np.ndarray, np.ndarray]]) -> None:
        nonlocal points, colors
        before = len(points)
        if before > 0 and size > 0:
            points, colors = reduce()
        removed[name] = before - len(points)

    def keep(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return points[mask], colors[mask]

    if config.outlier_std is not None:
        run(
            "outliers",
            lambda: keep(~_is_outlier(points, config.outlier_std, config.outlier_neighbours)),
        )
    if config.radius is not None:
        run(
            "radius",
            lambda: keep(_has_neighbours(points, config.radius * size, config.radius_neighbours)),
        )
    if config.voxel is not None:
        run("voxel", lambda: average_cells(points, colors, config.voxel * size)[:2])
    return CleanupResult(points, colors, removed)


def average_cells(
    points: np.ndarray, colors: np.ndarray, side: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Average the points in each cube: positions (M, 3), colors (M, 3) uint8, counts (M,)."""
    cells = np.floor(points / side).astype(np.int64)
    _, cell, count = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    cell = cell.ravel()

    def average(values: np.ndarray) -> np.ndarray:
        sums = [np.bincount(cell, v) for v in values.T.astype(float)]
        return np.stack(sums, axis=1) / count[:, None]

    return average(points), average(colors).round().astype(np.uint8), count


def _is_outlier(points: np.ndarray, deviations: float, neighbours: int) -> np.ndarray:
    """Points whose mean distance to their neighbours is unusually large, (N,) bool."""
    if len(points) <= neighbours:
        return np.zeros(len(points), bool)  # too few points to say what is usual
    distances = cKDTree(points).query(points, k=neighbours + 1, workers=-1)[0]
    means = distances[:, 1:].mean(axis=1)  # the nearest neighbour is the point itself
    return means > means.mean() + deviations * means.std()


def _has_neighbours(points: np.ndarray, radius: float, neighbours: int) -> np.ndarray:
    """Points with at least this many others within the radius, (N,) bool."""
    if len(points) <= neighbours:
        return np.zeros(len(points), bool)
    distances = cKDTree(points).query(points, k=neighbours + 1, workers=-1)[0]
    return distances[:, -1] <= radius
