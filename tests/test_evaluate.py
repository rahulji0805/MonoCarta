import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from monocarta.evaluate import (
    Trajectory,
    associate_timestamps,
    compute_ate_rmse,
    compute_rpe,
    evaluate_trajectory,
    read_tum_trajectory,
    write_tum_trajectory,
)
from monocarta.geometry import Sim3, apply_sim3, invert_pose, make_pose
from synthetic import make_trajectory

EVAL_APP = Path(__file__).parents[1] / "apps" / "eval_traj.py"
IDENTITY = Sim3(1.0, np.eye(3), np.zeros(3))


def transform_world(trajectory: Trajectory, sim3: Sim3) -> Trajectory:
    """Express the same camera motion in another world frame with another scale."""
    poses_wc = invert_pose(trajectory.poses_cw)
    moved = make_pose(sim3.R_dst_src @ poses_wc[:, :3, :3], apply_sim3(sim3, poses_wc[:, :3, 3]))
    return Trajectory(trajectory.timestamps, invert_pose(moved), trajectory.lost_timestamps)


def drop_frames(trajectory: Trajectory, start: int, stop: int) -> Trajectory:
    """Mark frames [start, stop) as LOST."""
    lost = np.zeros(len(trajectory.timestamps), dtype=bool)
    lost[start:stop] = True
    times = trajectory.timestamps
    return Trajectory(times[~lost], trajectory.poses_cw[~lost], times[lost])


# --- TUM files ---


def test_tum_file_stores_camera_to_world_in_xyzw_order(tmp_path):
    """Read a hand-written line: camera at (1, 2, 3), turned 90 degrees about z."""
    file = tmp_path / "gt.txt"
    file.write_text("# comment\n\n5.5 1 2 3 0 0 0.70710678 0.70710678\n")
    trajectory = read_tum_trajectory(file)
    np.testing.assert_allclose(trajectory.centers_w, [[1, 2, 3]], atol=1e-7)
    # The camera x axis points along world y, so R_cw maps world y to camera x.
    np.testing.assert_allclose(trajectory.poses_cw[0, :3, :3] @ [0, 1, 0], [1, 0, 0], atol=1e-7)


def test_tum_writer_output_is_camera_to_world(tmp_path):
    R_cw = Rotation.from_euler("z", -90, degrees=True).as_matrix()
    center = np.array([1.0, 2.0, 3.0])
    file = tmp_path / "out.txt"
    write_tum_trajectory(file, Trajectory(np.array([5.5]), make_pose(R_cw, -R_cw @ center)[None]))
    values = np.loadtxt(file)
    np.testing.assert_allclose(values[:4], [5.5, 1, 2, 3])
    quaternion = values[4:] * np.sign(values[7])
    np.testing.assert_allclose(quaternion, [0, 0, np.sqrt(0.5), np.sqrt(0.5)], atol=1e-8)


def test_tum_round_trip_keeps_poses_and_lost_frames(tmp_path):
    original = drop_frames(make_trajectory(), 20, 25)
    write_tum_trajectory(tmp_path / "t.txt", original)
    loaded = read_tum_trajectory(tmp_path / "t.txt")
    np.testing.assert_allclose(loaded.timestamps, original.timestamps, atol=1e-6)
    np.testing.assert_allclose(loaded.poses_cw, original.poses_cw, atol=1e-7)
    np.testing.assert_allclose(loaded.lost_timestamps, original.lost_timestamps, atol=1e-6)


@pytest.mark.parametrize("content", ["", "# only a comment\n", "1 2 3\n"])
def test_bad_tum_files_raise(tmp_path, content):
    (tmp_path / "bad.txt").write_text(content)
    with pytest.raises(ValueError):
        read_tum_trajectory(tmp_path / "bad.txt")


def test_trajectory_rejects_unordered_timestamps():
    with pytest.raises(ValueError, match="increasing"):
        Trajectory(np.array([1.0, 1.0]), np.tile(np.eye(4), (2, 1, 1)))


# --- Timestamp matching ---


def test_matching_with_missing_frames():
    times_gt = np.array([0.00, 0.01, 0.02, 0.03, 0.04, 0.05])
    times_est = np.array([0.001, 0.032, 0.5])
    indices_gt, indices_est = associate_timestamps(times_gt, times_est)
    np.testing.assert_array_equal(indices_gt, [0, 3])
    np.testing.assert_array_equal(indices_est, [0, 1])


def test_matching_is_one_to_one():
    # Both estimates are closest to 1.0; only the nearer one may use it.
    indices_gt, indices_est = associate_timestamps(np.array([1.0, 2.0]), np.array([0.99, 1.005]))
    np.testing.assert_array_equal(indices_gt, [0])
    np.testing.assert_array_equal(indices_est, [1])


def test_matching_tolerance_default_is_20_ms_and_configurable():
    a, b = np.array([1.0, 2.0]), np.array([1.019, 2.021])
    assert len(associate_timestamps(a, b)[0]) == 1
    assert len(associate_timestamps(a, b, max_time_diff=0.03)[0]) == 2
    assert len(associate_timestamps(a, b, max_time_diff=0.01)[0]) == 0


def test_matching_empty_and_single_inputs():
    assert len(associate_timestamps(np.empty(0), np.array([1.0]))[0]) == 0
    assert len(associate_timestamps(np.array([1.0]), np.empty(0))[0]) == 0
    assert len(associate_timestamps(np.array([1.0]), np.array([1.0]))[0]) == 1


@pytest.mark.parametrize("seed", range(5))
def test_matching_agrees_with_brute_force(seed):
    rng = np.random.default_rng(seed)
    a, b = np.sort(rng.uniform(0, 2, 60)), np.sort(rng.uniform(0, 2, 40))
    distance = np.abs(a[:, None] - b[None, :])
    expected = [
        (i, j)
        for i in range(60)
        for j in range(40)
        if distance[i, j] == distance[i].min() == distance[:, j].min() and distance[i, j] <= 0.02
    ]
    assert list(zip(*associate_timestamps(a, b), strict=True)) == expected


# --- Metrics, with the alignment given, so they do not depend on umeyama_sim3 ---


def test_ate_known_value():
    ref = np.zeros((2, 3))
    est = np.array([[3.0, 0.0, 0.0], [0.0, 4.0, 0.0]])
    assert compute_ate_rmse(ref, est, IDENTITY) == pytest.approx(np.sqrt((9 + 16) / 2))


def test_ate_applies_the_alignment_to_the_estimate():
    sim3 = Sim3(2.0, Rotation.from_euler("y", 90, degrees=True).as_matrix(), np.ones(3))
    est = make_trajectory().centers_w
    assert compute_ate_rmse(apply_sim3(sim3, est), est, sim3) < 1e-12


def test_rpe_ignores_the_world_frame_but_needs_the_scale():
    ref = make_trajectory()
    sim3 = Sim3(4.0, Rotation.from_euler("xyz", [10, 20, 30]).as_matrix(), np.ones(3))
    est = transform_world(ref, sim3)
    good = compute_rpe(ref, est, scale=1 / 4.0)
    assert good.translation_rmse < 1e-12
    assert good.rotation_rmse_deg < 1e-5
    assert (good.pairs_used, good.pairs_skipped_lost) == (60, 0)
    assert compute_rpe(ref, est, scale=1.0).translation_rmse > 0.1


def test_rpe_known_drift():
    """Straight motion at 1 m/s, estimated 10% too fast with 2 deg/s of false yaw."""
    times = np.arange(91) / 30.0
    centers = np.column_stack([times, np.zeros(91), np.zeros(91)])
    R_wc = Rotation.from_euler("x", 2.0 * times[:, None], degrees=True).as_matrix()
    ref = Trajectory(times, invert_pose(make_pose(np.tile(np.eye(3), (91, 1, 1)), centers)))
    est = Trajectory(times, invert_pose(make_pose(R_wc, 1.1 * centers)))
    result = compute_rpe(ref, est, scale=1.0)
    assert result.translation_rmse == pytest.approx(0.1)
    assert result.rotation_rmse_deg == pytest.approx(2.0)
    assert result.pairs_used == 61


def test_rpe_skips_pairs_across_a_lost_gap():
    """A jump after a gap must not count as motion error."""
    ref = make_trajectory(num_frames=120)
    est = drop_frames(ref, 50, 51)
    jump = est.timestamps > ref.timestamps[50]
    est.poses_cw[jump] = est.poses_cw[jump] @ make_pose(np.eye(3), [5.0, 0.0, 0.0])
    keep = np.arange(120) != 50
    matched_ref = Trajectory(ref.timestamps[keep], ref.poses_cw[keep])

    result = compute_rpe(matched_ref, est, scale=1.0)
    # 90 pairs exist without the gap. Frame 50 removes 2 of them, 29 more span it.
    assert (result.pairs_used, result.pairs_skipped_lost) == (59, 29)
    assert result.translation_rmse < 1e-9
    without_lost_info = Trajectory(est.timestamps, est.poses_cw)
    assert compute_rpe(matched_ref, without_lost_info, scale=1.0).translation_rmse > 1.0


def test_rpe_without_usable_pairs_is_nan_not_zero():
    trajectory = make_trajectory(num_frames=10)
    result = compute_rpe(trajectory, trajectory, scale=1.0)
    assert np.isnan(result.translation_rmse) and np.isnan(result.rotation_rmse_deg)
    assert result.pairs_used == 0


# --- End to end. These need umeyama_sim3 ---


@pytest.mark.me
def test_m0_acceptance_scaled_rotated_ground_truth():
    """M0 target: ATE below 1e-6 against a scaled, rotated copy."""
    ref = make_trajectory()
    R = Rotation.from_euler("xyz", [30, -80, 145], degrees=True).as_matrix()
    est = transform_world(ref, Sim3(0.37, R, np.array([4.0, -5.0, 6.0])))
    result = evaluate_trajectory(ref, est)
    assert result.ate_rmse < 1e-6
    assert result.rpe.translation_rmse < 1e-6
    assert result.scale == pytest.approx(1 / 0.37)
    assert result.matched_poses == 90
    assert result.tracked_percent == 100.0


@pytest.mark.me
def test_evaluation_reports_lost_frames():
    ref = make_trajectory()
    result = evaluate_trajectory(ref, drop_frames(ref, 40, 49))
    assert (result.matched_poses, result.lost_frames) == (81, 9)
    assert result.tracked_percent == pytest.approx(90.0)
    assert result.rpe.pairs_skipped_lost > 0


@pytest.mark.me
def test_eval_app_prints_a_report(tmp_path):
    write_tum_trajectory(tmp_path / "gt.txt", make_trajectory())
    write_tum_trajectory(tmp_path / "est.txt", drop_frames(make_trajectory(), 40, 49))
    run = subprocess.run(
        [sys.executable, EVAL_APP, tmp_path / "gt.txt", tmp_path / "est.txt"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "81/90 (90.0%)" in run.stdout
    assert "ATE RMSE" in run.stdout


def test_reader_keeps_the_first_of_repeated_timestamps(tmp_path):
    """The official fr2_desk and fr2_xyz ground truth files contain such lines."""
    file = tmp_path / "t.txt"
    file.write_text("1.0 1 0 0 0 0 0 1\n2.0 2 0 0 0 0 0 1\n2.0 3 0 0 0 0 0 1\n4.0 4 0 0 0 0 0 1\n")
    trajectory = read_tum_trajectory(file)
    np.testing.assert_allclose(trajectory.timestamps, [1, 2, 4])
    np.testing.assert_allclose(trajectory.centers_w[:, 0], [1, 2, 4])


def test_reader_rejects_time_going_backwards(tmp_path):
    file = tmp_path / "t.txt"
    file.write_text("2.0 1 0 0 0 0 0 1\n1.0 2 0 0 0 0 0 1\n")
    with pytest.raises(ValueError, match="increasing"):
        read_tum_trajectory(file)
