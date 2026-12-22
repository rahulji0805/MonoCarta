"""Detailed colored cloud of a finished map, for viewing only. Needs PyTorch.

Plane-sweep stereo: for every pixel of a keyframe, try many depths, project it into nearby
keyframes at each depth, and keep the depth where the small patches look most alike. A depth is
trusted only if the depth maps of other keyframes agree. See Collins, "A Space-Sweep Approach to
True Multi-Image Matching", CVPR 1996. Plain surfaces look alike at every depth and stay empty.
"""

from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from monocarta.camera import Camera
from monocarta.geometry import transform_points
from monocarta.map import KeyFrame, SlamMap


@dataclass(frozen=True)
class DenseConfig:
    """Resolution and quality checks."""

    width: int = 480  # of the depth maps
    depths: int = 64  # tried per pixel, evenly spaced in inverse depth
    max_keyframes: int = 120  # evenly chosen if there are more, to limit the time
    sources: int = 6  # keyframes each depth map is compared with
    angle_range_deg: tuple[float, float] = (3.0, 30.0)  # parallax: too small is inaccurate
    best_angle_deg: float = 9.0
    patch_radii: tuple[int, ...] = (2, 4)  # small patches give detail, large ones certainty
    min_similarity: float = 0.55  # normalized cross-correlation, 1 is identical
    check_views: int = 12
    min_agreeing: int = 3
    max_depth_difference: float = 0.012  # relative
    voxel_size: float = 0.004  # relative to the median depth


@dataclass(frozen=True)
class _Views:
    """All keyframes at the reduced resolution, V views of H x W pixels."""

    colors: np.ndarray  # (V, H, W, 3) RGB uint8, undistorted
    gray: torch.Tensor  # (V, H, W)
    T_cw: torch.Tensor  # (V, 4, 4)
    K: torch.Tensor  # (3, 3)
    rays: torch.Tensor  # (H * W, 3), with z = 1


def dense_cloud(
    camera: Camera, slam_map: SlamMap, config: DenseConfig | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """World points (N, 3) and RGB colors (N, 3). Requires `Slam(keep_images=True)`."""
    config = config or DenseConfig()
    keyframes = [k for k in slam_map.keyframes.values() if k.image is not None]
    if len(keyframes) > config.max_keyframes:
        chosen = np.linspace(0, len(keyframes) - 1, config.max_keyframes).round().astype(int)
        keyframes = [keyframes[i] for i in chosen]
    empty = np.empty((0, 3)), np.empty((0, 3), np.uint8)
    if len(keyframes) < 3:
        return empty
    with torch.inference_mode():
        views = _load_views(camera, keyframes, config.width)
        maps = [_depth_map(views, i, keyframes, slam_map, config) for i in range(len(keyframes))]
        depths = torch.stack(maps)
        centers = np.array([k.center_w for k in keyframes])
        points, colors = [], []
        for i in range(len(keyframes)):
            nearest = np.argsort(np.linalg.norm(centers - centers[i], axis=1))
            others = [j for j in nearest if j != i][: config.check_views]
            keep = _is_confirmed(views, depths, i, others, config)
            points.append(_to_world(views, i, depths[i].ravel(), keep))
            colors.append(views.colors[i].reshape(-1, 3)[keep.cpu().numpy()])
        if not any(len(p) for p in points):
            return empty
        voxel = config.voxel_size * float(depths[depths > 0].median())
    return _merge(np.concatenate(points), np.concatenate(colors), voxel)


def _load_views(camera: Camera, keyframes: list[KeyFrame], width: int) -> _Views:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scale = min(1.0, width / camera.width)
    size = round(camera.width * scale), round(camera.height * scale)
    distortion = np.array(camera.dist_coeffs, dtype=np.float64)
    colors = []
    for keyframe in keyframes:
        image = cv2.undistort(keyframe.image, camera.K, distortion if len(distortion) else None)
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        colors.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    gray = np.stack([cv2.cvtColor(c, cv2.COLOR_RGB2GRAY) for c in colors]).astype(np.float32) / 255
    K = camera.K.copy()
    K[:2] *= scale
    K[:2, 2] += (scale - 1) / 2  # pixel centres lie at whole numbers in both images
    rows, columns = np.mgrid[0 : size[1], 0 : size[0]]
    pixels = np.stack([columns, rows, np.ones_like(rows)], axis=-1).reshape(-1, 3)

    def to_device(array: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(array.astype(np.float32)).to(device)

    return _Views(
        np.stack(colors),
        to_device(gray),
        to_device(np.stack([k.T_cw for k in keyframes])),
        to_device(K),
        to_device(pixels @ np.linalg.inv(K).T),
    )


def _depth_map(
    views: _Views, index: int, keyframes: list[KeyFrame], slam_map: SlamMap, config: DenseConfig
) -> torch.Tensor:
    """Depth of every pixel (H, W), 0 where it is unknown."""
    height, width = views.gray.shape[1:]
    unknown = torch.zeros(height, width, device=views.gray.device)
    keyframe = keyframes[index]
    points_w = slam_map.positions[keyframe.point_ids[keyframe.tracked]]
    sources = _choose_sources(index, keyframes, points_w, config)
    if len(sources) < 2:
        return unknown
    near, far = np.percentile(transform_points(keyframe.T_cw, points_w)[:, 2], [1, 99])
    inverse = torch.linspace(1 / (1.4 * far), 1 / (0.7 * near), config.depths).to(unknown)

    reference = views.gray[index][None, None]
    statistics = [(r, *_mean_and_variance(reference, r)) for r in config.patch_radii]
    # A pixel seen at depth z appears at K * (z * R * ray + t); only z changes in the loop.
    T_sources_own = views.T_cw[sources] @ torch.linalg.inv(views.T_cw[index])
    directions = views.rays @ (views.K @ T_sources_own[:, :3, :3]).mT
    shifts = (T_sources_own[:, :3, 3] @ views.K.T)[:, None]
    scores = []
    for value in inverse:
        projected = directions / value + shifts
        pixels = projected[..., :2] / projected[..., 2:].clamp(min=1e-6)
        warped, inside = _sample(views.gray[sources], pixels.view(-1, height, width, 2))
        similarity = torch.zeros_like(warped)
        for radius, mean, variance in statistics:
            other_mean, other_variance = _mean_and_variance(warped, radius)
            covariance = _box(warped * reference, radius) - mean * other_mean
            similarity += covariance / torch.sqrt((variance * other_variance).clamp(min=1e-12))
        similarity = torch.where(inside, similarity / len(statistics), -1.0)
        # Something may hide the point in some views, so only the better half has a say.
        best = similarity.topk(max(2, len(sources) // 2), dim=0).values
        scores.append(best.mean(dim=0)[0])
    volume = torch.stack(scores)

    score, plane = volume.max(dim=0)
    middle = plane.clamp(1, config.depths - 2)
    before, at, after = (volume.gather(0, (middle + o)[None])[0] for o in (-1, 0, 1))
    # The peak of a parabola through three scores lies between the tried depths.
    offset = (before - after) / (2 * (before - 2 * at + after)).clamp(max=-1e-6)
    refined = inverse[0] + (middle + offset.clamp(-0.5, 0.5)) * (inverse[1] - inverse[0])
    good = (score > config.min_similarity) & (plane == middle)
    good &= statistics[-1][2][0, 0] > 1e-5  # some texture is needed
    return torch.where(good, 1 / refined, unknown)


def _choose_sources(
    index: int, keyframes: list[KeyFrame], points_w: np.ndarray, config: DenseConfig
) -> list[int]:
    """Keyframes that see the same points from a moderately different direction."""
    own = keyframes[index]
    if len(points_w) == 0:
        return []
    middle = np.median(points_w, axis=0)
    ids = own.point_ids[own.tracked]
    differences = {}
    for j, other in enumerate(keyframes):
        if j == index or np.count_nonzero(np.isin(ids, other.point_ids)) < 40:
            continue
        a, b = own.center_w - middle, other.center_w - middle
        cosine = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
        angle = np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))
        if config.angle_range_deg[0] < angle < config.angle_range_deg[1]:
            differences[j] = abs(angle - config.best_angle_deg)
    return sorted(differences, key=differences.get)[: config.sources]


def _is_confirmed(
    views: _Views, depths: torch.Tensor, index: int, others: list[int], config: DenseConfig
) -> torch.Tensor:
    """Mask (H * W,) of depths that enough other depth maps agree with."""
    height, width = depths.shape[1:]
    depth = depths[index].ravel()
    votes = torch.zeros_like(depth)
    for j in others:
        pixels, expected = _project(views, index, j, depth)
        found, inside = _sample(depths[j][None], pixels.view(1, height, width, 2), "nearest")
        found = found.ravel()
        close = (found - expected).abs() < config.max_depth_difference * expected
        votes += inside.ravel() & (found > 0) & close
    return (depth > 0) & (votes >= config.min_agreeing)


def _project(
    views: _Views, source: int, target: int, depth: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Where the pixels of one view appear in another: pixels (N, 2) and depths (N,)."""
    T_target_source = views.T_cw[target] @ torch.linalg.inv(views.T_cw[source])
    points = (views.rays * depth[:, None]) @ T_target_source[:3, :3].T + T_target_source[:3, 3]
    projected = points @ views.K.T
    return projected[:, :2] / projected[:, 2:].clamp(min=1e-6), points[:, 2]


def _sample(
    images: torch.Tensor, pixels: torch.Tensor, mode: str = "bilinear"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Read images (V, H, W) at pixels (V, H, W, 2): values and inside mask, (V, 1, H, W)."""
    limits = torch.tensor([images.shape[2] - 1, images.shape[1] - 1], device=images.device)
    inside = ((pixels >= 0) & (pixels <= limits)).all(dim=-1)[:, None]
    values = F.grid_sample(images[:, None], 2 * pixels / limits - 1, mode=mode, align_corners=True)
    return values, inside


def _box(images: torch.Tensor, radius: int) -> torch.Tensor:
    return F.avg_pool2d(images, 2 * radius + 1, 1, radius, count_include_pad=False)


def _mean_and_variance(images: torch.Tensor, radius: int) -> tuple[torch.Tensor, torch.Tensor]:
    mean = _box(images, radius)
    return mean, _box(images * images, radius) - mean**2


def _to_world(views: _Views, index: int, depth: torch.Tensor, keep: torch.Tensor) -> np.ndarray:
    T_wc = torch.linalg.inv(views.T_cw[index])
    points = (views.rays[keep] * depth[keep, None]) @ T_wc[:3, :3].T + T_wc[:3, 3]
    return points.cpu().numpy().astype(np.float64)


def _merge(points: np.ndarray, colors: np.ndarray, voxel: float) -> tuple[np.ndarray, np.ndarray]:
    """Average the points in each small cube, and drop cubes with one point or no neighbours."""
    cells = np.floor(points / voxel).astype(np.int64)
    _, cell, count = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    cell = cell.ravel()

    def average(values: np.ndarray) -> np.ndarray:
        return (
            np.stack([np.bincount(cell, v) for v in values.T.astype(float)], axis=1)
            / (count[:, None])
        )

    merged, merged_colors = average(points)[count >= 2], average(colors)[count >= 2]
    if len(merged) <= 8:
        return np.empty((0, 3)), np.empty((0, 3), np.uint8)
    distance = cKDTree(merged).query(merged, k=9, workers=-1)[0][:, -1]
    dense = distance < 4 * voxel
    return merged[dense], merged_colors[dense].round().astype(np.uint8)
