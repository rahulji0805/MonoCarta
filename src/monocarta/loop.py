"""Loop closure: recognize a known place, measure the drift, and spread the correction.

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
    apply_sim3,
    invert_pose,
    make_pose,
    transform_points,
    umeyama_sim3,
)
from monocarta.map import NO_POINT, KeyFrame, SlamMap
from monocarta.mapper import LocalMapper, optimize_map
from monocarta.matching import Matcher
from monocarta.optimizer import CHI2_2D

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LoopConfig:
    """A false loop ruins the map, while a missed one only leaves drift: be strict."""

    enabled: bool = True
    min_keyframe_gap: int = 20  # keyframe IDs between the two visits
    candidates: int = 3
    min_vote_ratio: float = 0.3  # relative to the best overlapping keyframe
    min_ransac_inliers: int = 20
    min_total_matches: int = 50  # after searching the whole old neighbourhood
    confirmations: int = 2  # consecutive keyframes that must find the same place
    search_radius_px: float = 8.0
    min_edge_points: int = 60  # shared points for a pose-graph edge
    ba_iterations: int = 15
    seed: int = 0


@dataclass(frozen=True)
class LoopMatch:
    """The current keyframe sees the place of an old keyframe."""

    old: KeyFrame
    S_current_old: Sim3  # maps old camera coordinates to current camera coordinates
    current_ids: np.ndarray  # (M,) duplicate points as known by the current keyframe
    old_ids: np.ndarray  # (M,) the same points as known by the old part of the map


class LoopCloser:
    """Checks every new keyframe for a loop."""

    def __init__(self, camera: Camera, matcher: Matcher, config: LoopConfig) -> None:
        self.camera = camera
        self.matcher = matcher
        self.config = config
        self.previous_match: int | None = None  # old keyframe ID found by the last keyframe
        self.agreeing = 0
        self.last_loop_id = -(10**9)
        self.closed: list[tuple[int, int]] = []  # frame indices (current, old)

    def process(self, slam_map: SlamMap, mapper: LocalMapper, keyframe: KeyFrame) -> bool:
        """Detect and close a loop. Returns True if the map was changed."""
        if keyframe.id - self.last_loop_id < 10:
            return False
        match = self.detect(slam_map, keyframe)
        if match is None:
            self.agreeing = 0
            return False
        same_place = self.agreeing > 0 and self._overlap(slam_map, match.old.id)
        self.agreeing = self.agreeing + 1 if same_place else 1
        self.previous_match = match.old.id
        if self.agreeing < self.config.confirmations:
            return False
        self._close(slam_map, mapper, keyframe, match)
        self.agreeing = 0
        self.last_loop_id = keyframe.id
        self.closed.append((keyframe.index, match.old.index))
        return True

    def _overlap(self, slam_map: SlamMap, old_id: int) -> bool:
        if self.previous_match not in slam_map.keyframes:
            return False
        ids = slam_map.keyframes[old_id].point_ids
        return self.previous_match in slam_map.shared_points(ids)

    def detect(self, slam_map: SlamMap, keyframe: KeyFrame) -> LoopMatch | None:
        """Find an old keyframe that shows the same place and survives geometric checks."""
        connected = self._connected(slam_map, keyframe)
        old = [
            k
            for k in slam_map.keyframes.values()
            if k.id not in connected and keyframe.id - k.id >= self.config.min_keyframe_gap
        ]
        if not old:
            return None
        neighbours = [slam_map.keyframes[k] for k in connected if k != keyframe.id][:5]
        votes = self._votes(keyframe, old)
        # How many votes an overlap yields depends on the scene, so neighbours set the bar.
        bar = self.config.min_vote_ratio * self._votes(keyframe, neighbours).max(initial=0)
        for index in np.argsort(-votes)[: self.config.candidates]:
            if votes[index] < max(bar, self.config.min_ransac_inliers):
                break
            match = self._verify(slam_map, keyframe, old[index])
            if match is not None:
                return match
        return None

    def _votes(self, keyframe: KeyFrame, others: list[KeyFrame]) -> np.ndarray:
        descriptors = [k.features.descriptors[k.tracked] for k in others]
        return self.matcher.similarity_votes(keyframe.features, descriptors)

    def _connected(self, slam_map: SlamMap, keyframe: KeyFrame) -> list[int]:
        """The keyframe, those sharing points with it, and their neighbours in turn."""
        direct = list(slam_map.shared_points(keyframe.point_ids))
        return list(slam_map.shared_points(slam_map.points_seen_by(direct[:10])))

    def _verify(self, slam_map: SlamMap, current: KeyFrame, old: KeyFrame) -> LoopMatch | None:
        matches = self.matcher.match(current.features, old.features)
        ids = np.column_stack([current.point_ids[matches[:, 0]], old.point_ids[matches[:, 1]]])
        both = np.all(ids != NO_POINT, axis=1) & (ids[:, 0] != ids[:, 1])
        matches, ids = matches[both], ids[both]
        if len(ids) < self.config.min_ransac_inliers:
            return None
        points_current = transform_points(current.T_cw, slam_map.positions[ids[:, 0]])
        points_old = transform_points(old.T_cw, slam_map.positions[ids[:, 1]])
        inliers = self._ransac(current, old, matches, points_current, points_old)
        if np.count_nonzero(inliers) < self.config.min_ransac_inliers:
            return None
        S_current_old = umeyama_sim3(points_old[inliers], points_current[inliers])
        return self._search_neighbourhood(slam_map, current, old, S_current_old)

    def _ransac(
        self,
        current: KeyFrame,
        old: KeyFrame,
        matches: np.ndarray,
        points_current: np.ndarray,
        points_old: np.ndarray,
    ) -> np.ndarray:
        """Largest set of 3D-3D matches (M,) that agrees on one similarity transform."""
        rng = np.random.default_rng(self.config.seed)
        best = np.zeros(len(matches), bool)
        for _ in range(200):
            sample = rng.choice(len(matches), 3, replace=False)
            try:
                S = umeyama_sim3(points_old[sample], points_current[sample])
            except ValueError:  # the three points are on one line
                continue
            if not 0.1 < S.scale < 10:
                continue
            inliers = self._agree(S, current, old, matches, points_current, points_old)
            if inliers.sum() > best.sum():
                best = inliers
        if best.sum() >= 3:  # one more pass with all inliers instead of only three points
            S = umeyama_sim3(points_old[best], points_current[best])
            best = self._agree(S, current, old, matches, points_current, points_old)
        return best

    def _agree(
        self,
        S_current_old: Sim3,
        current: KeyFrame,
        old: KeyFrame,
        matches: np.ndarray,
        points_current: np.ndarray,
        points_old: np.ndarray,
    ) -> np.ndarray:
        """Matches whose points land on each other's keypoints in both images, (M,) bool."""
        in_current = self.camera.project(apply_sim3(S_current_old, points_old))
        in_old = self.camera.project(apply_sim3(invert_sim3(S_current_old), points_current))
        agree = np.ones(len(matches), bool)
        for pixels, view, index in (
            (in_current, current, matches[:, 0]),
            (in_old, old, matches[:, 1]),
        ):
            errors = np.linalg.norm(pixels - view.features.keypoints[index], axis=1)
            # The points themselves carry some error, hence twice the usual threshold.
            agree &= errors < 2 * np.sqrt(CHI2_2D) * view.features.sizes[index]
        return agree

    def _search_neighbourhood(
        self, slam_map: SlamMap, current: KeyFrame, old: KeyFrame, S_current_old: Sim3
    ) -> LoopMatch | None:
        """Look for every point around the old keyframe. A true loop explains many of them."""
        neighbours = list(slam_map.shared_points(old.point_ids))[:10]
        ids = np.setdiff1d(slam_map.points_seen_by(neighbours), current.point_ids)
        points_old = transform_points(old.T_cw, slam_map.positions[ids])
        points_current = apply_sim3(S_current_old, points_old)
        pixels = self.camera.project(points_current)
        visible = self.camera.contains(pixels)
        ids, points_old = ids[visible], points_old[visible]
        distances = np.linalg.norm(points_current[visible], axis=1)
        if current.features.has_scale:
            # World sizes are in old units; the scale converts them to current units.
            sizes = S_current_old.scale * slam_map.world_sizes[ids] / distances
            sizes = np.maximum(sizes, 1.0)
        else:
            sizes = np.ones(len(ids))
        matches = self.matcher.match_projected(
            slam_map.descriptors[ids],
            pixels[visible],
            sizes,
            self.config.search_radius_px,
            current.features,
        )
        current_ids = current.point_ids[matches[:, 1]]
        known = current_ids != NO_POINT
        rows, current_ids = matches[known, 0], current_ids[known]
        if len(matches) < self.config.min_total_matches or len(rows) < 20:
            return None
        refined = umeyama_sim3(
            points_old[rows], transform_points(current.T_cw, slam_map.positions[current_ids])
        )
        # If the matches contained many errors, the transform would now jump away.
        if not 0.8 < refined.scale / S_current_old.scale < 1.25:
            return None
        return LoopMatch(old, S_current_old, current_ids, ids[rows])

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
        old_ids, first = np.unique(match.old_ids, return_index=True)
        duplicates = match.current_ids[first]
        clean = ~np.isin(duplicates, old_ids)
        slam_map.merge_points(duplicates[clean], old_ids[clean])
        # The two visits now coincide, so their remaining duplicates can be merged too.
        recent = [slam_map.keyframes[k] for k in list(slam_map.shared_points(current.point_ids))]
        around_old = list(slam_map.shared_points(match.old.point_ids))[:8]
        for keyframe in recent[:8]:
            for old_id in around_old:
                if old_id != keyframe.id:
                    mapper.fuse(slam_map, source=slam_map.keyframes[old_id], target=keyframe)
        optimize_map(self.camera, slam_map, list(slam_map.keyframes), [], self.config.ba_iterations)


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


def invert_sim3(sim3: Sim3) -> Sim3:
    """Swap source and destination."""
    R = sim3.R_dst_src.T
    return Sim3(1 / sim3.scale, R, -R @ sim3.t_dst_src / sim3.scale)
