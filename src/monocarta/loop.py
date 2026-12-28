"""Loop closure: recognize a known place, measure the drift, and spread the correction.
The same recognition joins two maps that were started separately.

Monocular maps drift in scale as well as in position, so the correction is a similarity
transform. See Strasdat et al., "Scale Drift-Aware Large Scale Monocular SLAM", RSS 2010.
"""

import logging
from dataclasses import dataclass

import numpy as np
import scipy.optimize
import scipy.sparse
from scipy.spatial.transform import Rotation

from monocarta.camera import Camera
from monocarta.geometry import (
    Sim3,
    invert_pose,
    make_pose,
    transform_points,
)
from monocarta.map import NO_POINT, KeyFrame, SlamMap
from monocarta.mapper import LocalMapper, optimize_map
from monocarta.matching import Matcher
from monocarta.optimizer import solve_pnp
from monocarta.tracker import predict_view

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LoopConfig:
    """A false loop ruins the map, while a missed one only leaves drift: be strict."""

    enabled: bool = True
    min_keyframe_gap: int = 20  # keyframe IDs between the two visits
    candidates: int = 3
    min_vote_ratio: float = 0.3  # relative to the best overlapping keyframe
    min_global_similarity: float = 0.20  # cosine floor when global descriptors are attached
    min_ransac_inliers: int = 20
    min_total_matches: int = 50  # after searching the whole old neighbourhood
    min_common_points: int = 15  # points known to both parts of the map, for the scale
    ransac_error_px: float = 4.0
    confirmations: int = 2  # consecutive keyframes that must find the same place
    search_radius_px: float = 8.0
    min_shared_points: int = 15  # with fewer shared points, keyframes count as unconnected
    min_edge_points: int = 60  # shared points for a pose-graph edge
    ba_iterations: int = 15
    seed: int = 0


@dataclass(frozen=True)
class LoopMatch:
    """The current keyframe sees the place of an old keyframe."""

    old: KeyFrame
    S_current_old: Sim3  # maps old camera coordinates to current camera coordinates
    current_ids: np.ndarray  # (M,) duplicate points as known by the current keyframe
    old_ids: np.ndarray  # (M,) the same points as known by the old part of the map, or old map


class _Confirmation:
    """Counts keyframes in a row that find the same place."""

    def __init__(self) -> None:
        self.count = 0
        self.place: KeyFrame | None = None  # found by the last keyframe

    def add(self, old_map: SlamMap, match: LoopMatch | None) -> int:
        """Take the result of the next keyframe. Returns how many agree so far."""
        if match is None:
            self.count = 0
            return 0
        same_place = self.count > 0 and self._overlap(old_map, match.old)
        self.count = self.count + 1 if same_place else 1
        self.place = match.old
        return self.count

    def _overlap(self, old_map: SlamMap, old: KeyFrame) -> bool:
        if old_map.keyframes.get(self.place.id) is not self.place:
            return False
        return self.place.id in old_map.shared_points(old.point_ids)


class LoopCloser:
    """Checks every new keyframe for a loop, and for places of other maps."""

    def __init__(self, camera: Camera, matcher: Matcher, config: LoopConfig) -> None:
        self.camera = camera
        self.matcher = matcher
        self.config = config
        self.closed: list[tuple[int, int]] = []  # frame indices (current, old)
        self.restart()

    def restart(self, last_loop_id: int = -(10**9)) -> None:
        """Forget unconfirmed places, because tracking continues in another map."""
        self.last_loop_id = last_loop_id
        self.loop = _Confirmation()
        self.join = _Confirmation()

    def process(self, slam_map: SlamMap, mapper: LocalMapper, keyframe: KeyFrame) -> bool:
        """Detect and close a loop. Returns True if the map was changed."""
        if keyframe.id - self.last_loop_id < 10:
            return False
        match = self.detect(slam_map, keyframe)
        if self.loop.add(slam_map, match) < self.config.confirmations:
            return False
        self._close(slam_map, mapper, keyframe, match)
        self.loop = _Confirmation()
        self.last_loop_id = keyframe.id
        self.closed.append((keyframe.index, match.old.index))
        return True

    def join_maps(
        self, maps: list[SlamMap], slam_map: SlamMap, mapper: LocalMapper, keyframe: KeyFrame
    ) -> tuple[SlamMap, SlamMap] | None:
        """Join the current map with another one if the keyframe shows a place of it.

        `maps` is in order of age. The older map takes in the newer one. Returns both, or None.
        """
        others = [m for m in maps if m is not slam_map]
        found = self._detect_other(slam_map, keyframe, others)
        other, match = found or (slam_map, None)
        if self.join.add(other, match) < self.config.confirmations:
            return None
        old, current_ids, old_ids = match.old, match.current_ids, match.old_ids
        logger.info(
            "join: frame %d sees the place of frame %d in another map (scale %.3f, %d points)",
            keyframe.index,
            old.index,
            match.S_current_old.scale,
            len(current_ids),
        )
        S_current_other = _between_worlds(keyframe, match)
        older, newer = (m for m in maps if m is slam_map or m is other)
        if older is slam_map:
            old_ids = old_ids + older.absorb(newer, S_current_other)
        else:
            current_ids = current_ids + older.absorb(newer, _invert(S_current_other))
        self._merge_places(older, mapper, keyframe, old, current_ids, old_ids)
        return older, newer

    def _detect_other(
        self, slam_map: SlamMap, keyframe: KeyFrame, others: list[SlamMap]
    ) -> tuple[SlamMap, LoopMatch] | None:
        connected = self._connected(slam_map, keyframe)
        for other in others:
            old = list(other.keyframes.values())
            match = self._recognize(slam_map, keyframe, connected, other, old)
            if match is not None:
                return other, match
        return None

    def detect(self, slam_map: SlamMap, keyframe: KeyFrame) -> LoopMatch | None:
        """Find an old keyframe that shows the same place and survives geometric checks."""
        connected = self._connected(slam_map, keyframe)
        old = [
            k
            for k in slam_map.keyframes.values()
            if k.id not in connected and keyframe.id - k.id >= self.config.min_keyframe_gap
        ]
        return self._recognize(slam_map, keyframe, connected, slam_map, old) if old else None

    def _recognize(
        self,
        slam_map: SlamMap,
        keyframe: KeyFrame,
        connected: list[int],
        old_map: SlamMap,
        old: list[KeyFrame],
    ) -> LoopMatch | None:
        """Find the place of the keyframe among keyframes of `old_map`, often the same map."""
        neighbours = [slam_map.keyframes[k] for k in connected if k != keyframe.id][:5]
        votes = self._votes(keyframe, old)
        using_global = _has_global_descriptors(keyframe, old)
        # How many votes an overlap yields depends on the scene, so neighbours set the bar.
        bar = self.config.min_vote_ratio * self._votes(keyframe, neighbours).max(initial=0)
        floor = (
            self.config.min_global_similarity if using_global else self.config.min_ransac_inliers
        )
        for index in np.argsort(-votes)[: self.config.candidates]:
            if votes[index] < max(bar, floor):
                break
            match = self._verify(slam_map, keyframe, old_map, old[index])
            if match is not None:
                return match
        return None

    def _votes(self, keyframe: KeyFrame, others: list[KeyFrame]) -> np.ndarray:
        if _has_global_descriptors(keyframe, others):
            query = keyframe.features.cache["global_descriptor"]
            other_vecs = np.stack([k.features.cache["global_descriptor"] for k in others])
            return np.clip(other_vecs @ query, 0.0, 1.0)
        descriptors = [k.features.descriptors[k.tracked] for k in others]
        return self.matcher.similarity_votes(keyframe.features, descriptors)

    def _connected(self, slam_map: SlamMap, keyframe: KeyFrame) -> list[int]:
        """Keyframes that already share points with this one, most first.

        Indirect neighbours are left out on purpose. In a small room everything is linked
        through a few steps, even when the map has drifted and shows a place twice.
        """
        shared = slam_map.shared_points(keyframe.point_ids)
        return [k for k, count in shared.items() if count >= self.config.min_shared_points]

    def _verify(
        self, slam_map: SlamMap, current: KeyFrame, old_map: SlamMap, old: KeyFrame
    ) -> LoopMatch | None:
        """Locate the current keyframe in the old part of the map, in old units.

        This needs 3D points on the old side only. Requiring them on both sides would throw
        away most matches, because each keyframe has points for a minority of its features.
        """
        matches = self.matcher.match(current.features, old.features)
        ids = old.point_ids[matches[:, 1]]
        matches, ids = matches[ids != NO_POINT], ids[ids != NO_POINT]
        solution = self._locate(old_map, current, ids, matches[:, 0])
        if solution is None or np.count_nonzero(solution[1]) < self.config.min_ransac_inliers:
            return None

        # A true loop explains many of the points around the old keyframe.
        known = current.point_ids if old_map is slam_map else np.empty(0, int)
        ids, indices = self._search_neighbourhood(old_map, current, old, solution[0], known)
        solution = self._locate(old_map, current, ids, indices)
        if solution is None or np.count_nonzero(solution[1]) < self.config.min_total_matches:
            return None
        T_cw_old, inliers = solution
        ids, indices = ids[inliers], indices[inliers]
        return self._measure_scale(slam_map, current, old_map, old, T_cw_old, ids, indices)

    def _locate(
        self, slam_map: SlamMap, current: KeyFrame, ids: np.ndarray, indices: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray] | None:
        return solve_pnp(
            self.camera,
            slam_map.positions[ids],
            current.features.keypoints[indices],
            current.features.sizes[indices],
            self.config.ransac_error_px,
            seed=[self.config.seed, current.index],
        )

    def _search_neighbourhood(
        self,
        slam_map: SlamMap,
        current: KeyFrame,
        old: KeyFrame,
        T_cw_old: np.ndarray,
        known_ids: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Points around the old keyframe that appear in the current one: IDs, feature indices.

        `slam_map` is the map of the old keyframe. Points in `known_ids` are left out.
        """
        neighbours = list(slam_map.shared_points(old.point_ids))[:10]
        ids = np.setdiff1d(slam_map.points_seen_by(neighbours), known_ids)
        pixels, sizes, visible = predict_view(
            self.camera, slam_map, ids, T_cw_old, current.features.has_scale
        )
        ids = ids[visible]
        matches = self.matcher.match_projected(
            slam_map.descriptors[ids],
            pixels[visible],
            sizes[visible],
            self.config.search_radius_px,
            current.features,
        )
        return ids[matches[:, 0]], matches[:, 1]

    def _measure_scale(
        self,
        slam_map: SlamMap,
        current: KeyFrame,
        old_map: SlamMap,
        old: KeyFrame,
        T_cw_old: np.ndarray,
        old_ids: np.ndarray,
        indices: np.ndarray,
    ) -> LoopMatch | None:
        """Scale drift: compare the depths of points that exist in both parts, or both maps."""
        current_ids = current.point_ids[indices]
        known = current_ids != NO_POINT
        old_ids, current_ids = old_ids[known], current_ids[known]
        if len(old_ids) < self.config.min_common_points:
            return None
        depth_current = transform_points(current.T_cw, slam_map.positions[current_ids])[:, 2]
        depth_old = transform_points(T_cw_old, old_map.positions[old_ids])[:, 2]
        ratios = depth_current / depth_old
        scale = float(np.median(ratios))
        # Depths of single points are noisy, but a real scale makes most of them agree.
        agree = np.abs(ratios / scale - 1) < 0.25
        if scale <= 0 or np.count_nonzero(agree) < self.config.min_common_points:
            return None
        T_current_old = T_cw_old @ invert_pose(old.T_cw)
        S_current_old = Sim3(scale, T_current_old[:3, :3], scale * T_current_old[:3, 3])
        return LoopMatch(old, S_current_old, current_ids[agree], old_ids[agree])

    def _close(
        self, slam_map: SlamMap, mapper: LocalMapper, current: KeyFrame, match: LoopMatch
    ) -> None:
        logger.info(
            "loop: frame %d sees the place of frame %d (scale drift %.3f, %d points)",
            current.index,
            match.old.index,
            match.S_current_old.scale,
            len(match.current_ids),
        )
        correct_drift(slam_map, current, match, self.config.min_edge_points)
        self._merge_places(slam_map, mapper, current, match.old, match.current_ids, match.old_ids)

    def _merge_places(
        self,
        slam_map: SlamMap,
        mapper: LocalMapper,
        current: KeyFrame,
        old: KeyFrame,
        current_ids: np.ndarray,
        old_ids: np.ndarray,
    ) -> None:
        """Merge the points of a place that is in the map twice, then refine the whole map."""
        old_ids, first = np.unique(old_ids, return_index=True)
        duplicates = current_ids[first]
        clean = ~np.isin(duplicates, old_ids)
        slam_map.merge_points(duplicates[clean], old_ids[clean])
        # The two visits now coincide, so their remaining duplicates can be merged too.
        recent = [slam_map.keyframes[k] for k in list(slam_map.shared_points(current.point_ids))]
        around_old = list(slam_map.shared_points(old.point_ids))[:8]
        for keyframe in recent[:8]:
            for old_id in around_old:
                if old_id != keyframe.id:
                    mapper.fuse(slam_map, source=slam_map.keyframes[old_id], target=keyframe)
        optimize_map(self.camera, slam_map, list(slam_map.keyframes), [], self.config.ba_iterations)


def _has_global_descriptors(keyframe: KeyFrame, others: list[KeyFrame]) -> bool:
    return (
        bool(others)
        and keyframe.features.cache.get("global_descriptor") is not None
        and all(k.features.cache.get("global_descriptor") is not None for k in others)
    )


def _between_worlds(current: KeyFrame, match: LoopMatch) -> Sim3:
    """From the world of the old keyframe to that of the current one, S_current_old."""
    scale, R, t = match.S_current_old
    R_current_old = current.T_cw[:3, :3].T @ R @ match.old.T_cw[:3, :3]
    moved = scale * R @ match.old.T_cw[:3, 3] + t - current.T_cw[:3, 3]
    return Sim3(scale, R_current_old, current.T_cw[:3, :3].T @ moved)


def _invert(similarity: Sim3) -> Sim3:
    scale, R, t = similarity
    return Sim3(1 / scale, R.T, -R.T @ t / scale)


def correct_drift(
    slam_map: SlamMap, current: KeyFrame, match: LoopMatch, min_edge_points: int
) -> None:
    """Optimize the pose graph, then move keyframes, points and attached frames."""
    keyframes = list(slam_map.keyframes.values())
    row_of = {k.id: row for row, k in enumerate(keyframes)}
    poses = np.stack([k.T_cw for k in keyframes])
    edges = _graph_edges(slam_map, keyframes, row_of, min_edge_points)
    relative = poses[edges[:, 0]] @ invert_pose(poses[edges[:, 1]])
    graph = PoseGraph(
        first=np.r_[edges[:, 0], row_of[current.id]],
        second=np.r_[edges[:, 1], row_of[match.old.id]],
        scales=np.r_[np.ones(len(edges)), match.S_current_old.scale],
        rotations=np.concatenate([relative[:, :3, :3], match.S_current_old.R_dst_src[None]]),
        translations=np.vstack([relative[:, :3, 3], match.S_current_old.t_dst_src]),
        fixed=row_of[match.old.id],
    )
    scales, rotations, translations = optimize_pose_graph(graph, poses)

    point_ids = np.flatnonzero(slam_map.alive)
    owner = np.full(len(slam_map.positions), -1)
    for row, keyframe in enumerate(keyframes):
        ids = keyframe.point_ids[keyframe.tracked]
        owner[ids[owner[ids] == -1]] = row
    point_ids = point_ids[owner[point_ids] >= 0]
    rows = owner[point_ids]
    # Points keep their place relative to the keyframe that owns them, up to its new scale.
    points_cam = (
        np.einsum("nij,nj->ni", poses[rows, :3, :3], slam_map.positions[point_ids])
        + poses[rows, :3, 3]
    )
    centered = (points_cam - translations[rows]) / scales[rows, None]
    slam_map.positions[point_ids] = np.einsum("nji,nj->ni", rotations[rows], centered)
    slam_map.world_sizes[point_ids] /= scales[rows]
    # A pose cannot hold a scale. Dividing by it gives the same image: x and x / s project alike.
    new_poses = make_pose(rotations, translations / scales[:, None])
    for keyframe, pose, scale in zip(keyframes, new_poses, scales, strict=True):
        keyframe.T_cw = pose
        keyframe.scale /= scale


def _graph_edges(
    slam_map: SlamMap, keyframes: list[KeyFrame], row_of: dict[int, int], min_points: int
) -> np.ndarray:
    """Pairs of rows (E, 2): consecutive keyframes, and those that share many points."""
    edges = {(row, row + 1) for row in range(len(keyframes) - 1)}
    for keyframe in keyframes:
        for other, count in slam_map.shared_points(keyframe.point_ids).items():
            if count >= min_points and row_of[other] > row_of[keyframe.id]:
                edges.add((row_of[keyframe.id], row_of[other]))
    return np.array(sorted(edges))


@dataclass(frozen=True)
class PoseGraph:
    """E measured similarities S_first_second between N keyframes."""

    first: np.ndarray  # (E,)
    second: np.ndarray  # (E,)
    scales: np.ndarray  # (E,)
    rotations: np.ndarray  # (E, 3, 3)
    translations: np.ndarray  # (E, 3)
    fixed: int  # this keyframe does not move


def pose_graph_residual(
    graph: PoseGraph, scales: np.ndarray, rotations: np.ndarray, translations: np.ndarray
) -> np.ndarray:
    """How much each edge disagrees with the current keyframe similarities S_iw, (E, 7).

    A perfect edge satisfies S_iw = S_ij * S_jw, so S_ij * S_jw * S_iw^-1 is the identity.
    The residual is that product written as rotation vector, translation and log scale, all
    of which are zero for the identity.
    """
    i, j = graph.first, graph.second
    scale = graph.scales * scales[j] / scales[i]
    R = graph.rotations @ rotations[j] @ np.swapaxes(rotations[i], 1, 2)
    moved = graph.scales[:, None] * np.einsum("eij,ej->ei", graph.rotations, translations[j])
    back = scale[:, None] * np.einsum("eij,ej->ei", R, translations[i])
    t = moved + graph.translations - back
    return np.hstack([Rotation.from_matrix(R).as_rotvec(), t, np.log(scale)[:, None]])


def optimize_pose_graph(
    graph: PoseGraph, poses_cw: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find S_iw = (scale, R, t) of all keyframes, starting from the poses (N, 4, 4)."""
    count, num_edges = len(poses_cw), len(graph.first)
    start_R, start_t = poses_cw[:, :3, :3], poses_cw[:, :3, 3]

    def unpack(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        steps = x.reshape(count, 7).copy()
        steps[graph.fixed] = 0.0
        rotations = Rotation.from_rotvec(steps[:, :3]).as_matrix() @ start_R
        return np.exp(steps[:, 6]), rotations, start_t + steps[:, 3:6]

    # Each residual depends on two keyframes only; telling SciPy makes this fast.
    rows = np.repeat(np.arange(7 * num_edges), 14)
    columns = np.stack([graph.first, graph.second], axis=1)[:, None, :, None] * 7 + np.arange(7)
    columns = np.broadcast_to(columns, (num_edges, 7, 2, 7)).ravel()
    pattern = scipy.sparse.csr_array(
        (np.ones(len(rows)), (rows, columns)), shape=(7 * num_edges, 7 * count)
    )
    solution = scipy.optimize.least_squares(
        lambda x: pose_graph_residual(graph, *unpack(x)).ravel(),
        np.zeros(7 * count),
        jac_sparsity=pattern,
        max_nfev=30,
    )
    return unpack(solution.x)
