"""Trajectory files and accuracy metrics (ATE and RPE).

Definitions follow J. Sturm et al., "A Benchmark for the Evaluation of RGB-D SLAM
Systems", IROS 2012, with Sim(3) alignment because monocular scale is unknown.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from monocarta.geometry import (
    Sim3,
    apply_sim3,
    invert_pose,
    make_pose,
    quaternions_to_rotations,
    rotation_angles,
    rotations_to_quaternions,
    umeyama_sim3,
)

LOST_PREFIX = "# LOST"


@dataclass(frozen=True)
class Trajectory:
    """Camera poses over time, plus the times at which the camera had no pose."""

    timestamps: np.ndarray  # (N,) seconds, strictly increasing
    poses_cw: np.ndarray  # (N, 4, 4)
    lost_timestamps: np.ndarray = field(default_factory=lambda: np.empty(0))  # (L,)

    def __post_init__(self) -> None:
        if self.poses_cw.shape != (len(self.timestamps), 4, 4):
            raise ValueError(
                f"{len(self.timestamps)} timestamps do not match poses {self.poses_cw.shape}"
            )
        if np.any(np.diff(self.timestamps) <= 0):
            raise ValueError("trajectory timestamps must be strictly increasing")

    @property
    def centers_w(self) -> np.ndarray:
        """Camera centres in the world frame, (N, 3)."""
        return invert_pose(self.poses_cw)[:, :3, 3]


@dataclass(frozen=True)
class RpeResult:
    """RMSE of the relative pose error. NaN if no pair could be used."""

    translation_rmse: float  # metres (reference units)
    rotation_rmse_deg: float
    pairs_used: int
    pairs_skipped_lost: int


@dataclass(frozen=True)
class EvaluationResult:
    """Everything needed to judge one run. ATE alone hides frames that were lost."""

    ate_rmse: float  # metres (reference units)
    rpe: RpeResult
    scale: float
    matched_poses: int
    estimated_poses: int
    lost_frames: int

    @property
    def tracked_percent(self) -> float:
        """Share of input frames that received a pose."""
        return 100.0 * self.estimated_poses / (self.estimated_poses + self.lost_frames)


def read_tum_trajectory(path: str | Path) -> Trajectory:
    """Read `timestamp tx ty tz qx qy qz qw` lines, which store T_wc, and return T_cw."""
    lost = []
    rows = []
    with open(path, encoding="utf-8") as file:
        for number, line in enumerate(file, start=1):
            if line.startswith(LOST_PREFIX):
                lost.append(float(line[len(LOST_PREFIX) :]))
            elif line.strip() and not line.startswith("#"):
                row = [float(value) for value in line.split()]
                if len(row) != 8:
                    raise ValueError(f"{path}:{number}: expected 8 values, found {len(row)}")
                rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no poses found")
    data = np.array(rows)
    # Some official TUM files repeat a timestamp with a nearly equal pose: keep the first.
    is_repeat = np.diff(data[:, 0], prepend=-np.inf) == 0
    data = data[~is_repeat]
    poses_wc = make_pose(quaternions_to_rotations(data[:, 4:8]), data[:, 1:4])
    return Trajectory(data[:, 0], invert_pose(poses_wc), np.array(lost))


def write_tum_trajectory(path: str | Path, trajectory: Trajectory) -> None:
    """Write a trajectory in TUM format (T_wc), readable by other tools.

    Lost frames become comment lines: other tools skip them, and we can still tell a
    tracking gap from a normal pause between frames.
    """
    poses_wc = invert_pose(trajectory.poses_cw)
    quaternions = rotations_to_quaternions(poses_wc[:, :3, :3])
    lines = [
        (timestamp, f"{timestamp:.6f} " + " ".join(f"{value:.9f}" for value in values))
        for timestamp, values in zip(
            trajectory.timestamps, np.hstack([poses_wc[:, :3, 3], quaternions]), strict=True
        )
    ]
    lines += [(t, f"{LOST_PREFIX} {t:.6f}") for t in trajectory.lost_timestamps]
    lines.sort(key=lambda line: line[0])
    with open(path, "w", encoding="utf-8") as file:
        file.write("# timestamp tx ty tz qx qy qz qw (camera-to-world)\n")
        file.writelines(text + "\n" for _, text in lines)


def associate_timestamps(
    times_a: np.ndarray, times_b: np.ndarray, max_time_diff: float = 0.02
) -> tuple[np.ndarray, np.ndarray]:
    """Match two increasing timestamp arrays one-to-one.

    A pair is kept only if each is the other's nearest neighbour, so no timestamp can be
    used twice. Returns index arrays (M,) into times_a and times_b.
    """
    if len(times_a) == 0 or len(times_b) == 0:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    nearest_b = _nearest_indices(times_a, times_b)
    nearest_a = _nearest_indices(times_b, times_a)
    indices_a = np.arange(len(times_a))
    is_mutual = nearest_a[nearest_b] == indices_a
    is_close = np.abs(times_a - times_b[nearest_b]) <= max_time_diff
    keep = is_mutual & is_close
    return indices_a[keep], nearest_b[keep]


def compute_ate_rmse(centers_ref: np.ndarray, centers_est: np.ndarray, sim3_ref_est: Sim3) -> float:
    """RMSE of the distance between matched camera centres (N, 3) after alignment."""
    errors = centers_ref - apply_sim3(sim3_ref_est, centers_est)
    return float(np.sqrt(np.mean(np.sum(errors**2, axis=1))))


def compute_rpe(
    reference: Trajectory,
    estimate: Trajectory,
    scale: float,
    delta: float = 1.0,
    max_time_diff: float = 0.02,
) -> RpeResult:
    """Compare camera motion over `delta` seconds between matched trajectories.

    Pose i of `reference` must correspond to pose i of `estimate`. `scale` converts
    estimate units to reference units. Pairs with a lost frame between them are skipped,
    because after a relocalization the motion no longer measures continuous tracking.
    """
    times = estimate.timestamps
    first = np.arange(len(times))
    second = _nearest_indices(times + delta, times)
    has_partner = (np.abs(times[second] - times - delta) <= max_time_diff) & (second > first)
    first, second = first[has_partner], second[has_partner]

    lost = np.sort(estimate.lost_timestamps)
    lost_before = np.searchsorted(lost, times)
    crosses_gap = lost_before[first] != lost_before[second]
    first, second = first[~crosses_gap], second[~crosses_gap]
    skipped = int(np.count_nonzero(crosses_gap))
    if len(first) == 0:
        return RpeResult(np.nan, np.nan, 0, skipped)

    scaled_poses_cw = estimate.poses_cw.copy()
    scaled_poses_cw[:, :3, 3] *= scale
    motion_ref = _relative_motion(reference.poses_cw, first, second)
    motion_est = _relative_motion(scaled_poses_cw, first, second)
    error = invert_pose(motion_ref) @ motion_est
    squared_distances = np.sum(error[:, :3, 3] ** 2, axis=1)
    angles = rotation_angles(error[:, :3, :3])
    return RpeResult(
        translation_rmse=float(np.sqrt(np.mean(squared_distances))),
        rotation_rmse_deg=float(np.rad2deg(np.sqrt(np.mean(angles**2)))),
        pairs_used=len(first),
        pairs_skipped_lost=skipped,
    )


def evaluate_trajectory(
    reference: Trajectory,
    estimate: Trajectory,
    max_time_diff: float = 0.02,
    rpe_delta: float = 1.0,
) -> EvaluationResult:
    """Match by timestamp, align with Sim(3), and compute ATE and RPE."""
    indices_ref, indices_est = associate_timestamps(
        reference.timestamps, estimate.timestamps, max_time_diff
    )
    matched_ref = Trajectory(reference.timestamps[indices_ref], reference.poses_cw[indices_ref])
    matched_est = Trajectory(
        estimate.timestamps[indices_est],
        estimate.poses_cw[indices_est],
        estimate.lost_timestamps,
    )
    sim3_ref_est = umeyama_sim3(matched_est.centers_w, matched_ref.centers_w)
    return EvaluationResult(
        ate_rmse=compute_ate_rmse(matched_ref.centers_w, matched_est.centers_w, sim3_ref_est),
        rpe=compute_rpe(matched_ref, matched_est, sim3_ref_est.scale, rpe_delta, max_time_diff),
        scale=sim3_ref_est.scale,
        matched_poses=len(indices_est),
        estimated_poses=len(estimate.timestamps),
        lost_frames=len(estimate.lost_timestamps),
    )


def _nearest_indices(queries: np.ndarray, sorted_times: np.ndarray) -> np.ndarray:
    """Index of the closest entry of sorted_times (N,) for each query (M,), shape (M,)."""
    right = np.clip(np.searchsorted(sorted_times, queries), 1, max(len(sorted_times) - 1, 1))
    left = right - 1
    right = np.minimum(right, len(sorted_times) - 1)
    left_is_closer = queries - sorted_times[left] <= sorted_times[right] - queries
    return np.where(left_is_closer, left, right)


def _relative_motion(poses_cw: np.ndarray, first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Pose of camera `second` seen from camera `first`: T_c1_w * T_w_c2, (M, 4, 4)."""
    return poses_cw[first] @ invert_pose(poses_cw[second])
