"""Optional surface from the detailed cloud. Needs scikit-image.

Every grid node near the cloud gets its signed distance to the surface: how far it lies in front
of the closest points, measured along their normals. The surface is where this is zero, found with
marching cubes. See Hoppe et al., "Surface Reconstruction from Unorganized Points", SIGGRAPH 1992.
Nothing is invented where there are no points: holes in the cloud stay holes in the mesh.
"""

from dataclasses import dataclass

import numpy as np
import scipy.ndimage
import scipy.sparse
from scipy.spatial import cKDTree

from monocarta.cloud import scene_size


@dataclass(frozen=True)
class MeshConfig:
    """Resolution and trimming. Lengths other than `cell` are in cells."""

    cell: float = 0.02  # grid spacing, relative to the scene size
    max_nodes: int = 40_000_000  # a larger grid gets larger cells
    normal_neighbours: int = 20
    distance_neighbours: int = 8
    reach: float = 3.0  # nodes further from the cloud have no distance
    min_support: int = 6  # points needed within the reach; fewer are trimmed
    max_gap: float = 1.2  # a vertex further from its closest point is trimmed
    min_component: int = 200  # faces; smaller loose pieces are dropped


@dataclass(frozen=True)
class Mesh:
    """Triangles with a color per vertex. Seen from the cameras, corners run anticlockwise."""

    vertices: np.ndarray  # (V, 3)
    colors: np.ndarray  # (V, 3) RGB uint8
    faces: np.ndarray  # (F, 3) rows of `vertices`


EMPTY = Mesh(np.empty((0, 3)), np.empty((0, 3), np.uint8), np.empty((0, 3), np.int64))


def build_mesh(
    points: np.ndarray, colors: np.ndarray, centers_w: np.ndarray, config: MeshConfig | None = None
) -> Mesh:
    """Mesh of a cloud (N, 3) that was seen from the camera centres (M, 3)."""
    # Imported here because scikit-image is optional.
    from skimage.measure import marching_cubes

    config = config or MeshConfig()
    if len(points) <= config.normal_neighbours or len(centers_w) == 0:
        return EMPTY
    tree = cKDTree(points)
    normals = estimate_normals(points, tree, centers_w, config.normal_neighbours)

    # The grid leaves room for the reach, so the surface never touches its border.
    cell = config.cell * scene_size(points)
    low, high = points.min(axis=0), points.max(axis=0)
    margin = np.ceil(config.reach) + 1
    cell = max(cell, float(np.prod(high - low + 1e-9) / config.max_nodes) ** (1 / 3))
    origin = low - margin * cell
    shape = tuple(np.ceil((high - low) / cell + 2 * margin).astype(int) + 1)

    occupied = np.zeros(shape, bool)
    occupied[tuple(np.rint((points - origin) / cell).astype(int).T)] = True
    near = scipy.ndimage.binary_dilation(occupied, iterations=int(np.ceil(config.reach)))
    nodes = np.argwhere(near)
    distances, supported = _signed_distances(
        origin + cell * nodes, points, normals, tree, cell, config
    )
    volume = np.full(shape, config.reach * cell, np.float32)
    known = np.zeros(shape, bool)
    index = tuple(nodes[supported].T)
    volume[index], known[index] = distances[supported], True
    if not known.any() or volume[known].min() >= 0 or volume[known].max() <= 0:
        return EMPTY
    # A cube is usable only if all its corners are known. scikit-image names a cube by its corner
    # with the highest indices, so these are the node itself and the ones before it.
    cubes = scipy.ndimage.binary_erosion(known, np.ones((2, 2, 2)))
    if not cubes.any():
        return EMPTY
    try:
        vertices, faces, _, _ = marching_cubes(
            volume, 0.0, mask=cubes, gradient_direction="descent", allow_degenerate=False
        )
    except (ValueError, RuntimeError):  # no surface inside the mask
        return EMPTY
    vertices = origin + cell * vertices.astype(np.float64)

    gaps, closest = tree.query(vertices, k=4, workers=-1)
    faces = faces[np.all((gaps[:, 0] <= config.max_gap * cell)[faces], axis=1)]
    faces = _drop_small_components(faces, len(vertices), config.min_component)
    used, renumbered = np.unique(faces, return_inverse=True)
    vertex_colors = colors[closest[used]].astype(float).mean(axis=1).round().astype(np.uint8)
    return Mesh(vertices[used], vertex_colors, renumbered.reshape(-1, 3).astype(np.int64))


def estimate_normals(
    points: np.ndarray, tree: cKDTree, centers_w: np.ndarray, neighbours: int
) -> np.ndarray:
    """Unit normals (N, 3) from a plane through the neighbours, turned towards the cameras."""
    normals = np.empty_like(points, dtype=np.float64)
    for start in range(0, len(points), 100_000):  # in parts, to limit the memory
        part = slice(start, start + 100_000)
        around = points[tree.query(points[part], k=neighbours, workers=-1)[1]]
        centered = around - around.mean(axis=1, keepdims=True)
        covariance = np.einsum("nki,nkj->nij", centered, centered)
        normals[part] = np.linalg.eigh(covariance)[1][:, :, 0]
    # The closest camera is the most likely one to have seen the point.
    nearest = centers_w[cKDTree(centers_w).query(points)[1]]
    away = np.sum((nearest - points) * normals, axis=1) < 0
    normals[away] *= -1
    return normals


def _signed_distances(
    nodes: np.ndarray,
    points: np.ndarray,
    normals: np.ndarray,
    tree: cKDTree,
    cell: float,
    config: MeshConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Distance in front of the surface (N,), and whether enough points support it (N,)."""
    values = np.zeros(len(nodes))
    supported = np.zeros(len(nodes), bool)
    count = max(config.distance_neighbours, config.min_support)
    for start in range(0, len(nodes), 500_000):
        part = slice(start, start + 500_000)
        distances, rows = tree.query(
            nodes[part], k=count, distance_upper_bound=config.reach * cell, workers=-1
        )
        found = np.isfinite(distances)
        rows = np.where(found, rows, 0)
        weights = np.where(found, np.exp(-((distances / cell) ** 2) / 2), 0.0) + 1e-12 * found
        heights = np.einsum("nki,nki->nk", nodes[part][:, None] - points[rows], normals[rows])
        values[part] = np.sum(weights * heights, axis=1) / np.maximum(weights.sum(axis=1), 1e-30)
        supported[part] = found.sum(axis=1) >= config.min_support
    return values, supported


def _drop_small_components(faces: np.ndarray, count: int, minimum: int) -> np.ndarray:
    """Remove loose pieces with fewer faces than the minimum."""
    if len(faces) == 0:
        return faces
    edges = np.vstack([faces[:, :2], faces[:, 1:]])
    graph = scipy.sparse.coo_array((np.ones(len(edges)), edges.T), shape=(count, count))
    labels = scipy.sparse.csgraph.connected_components(graph, directed=False)[1]
    sizes = np.bincount(labels[faces[:, 0]], minlength=labels.max() + 1)
    return faces[sizes[labels[faces[:, 0]]] >= minimum]
