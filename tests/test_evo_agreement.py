"""Cross-check our metrics against the independent `evo` tool (dev dependency)."""

import numpy as np
import pytest
from evo.core import metrics, sync
from evo.core.units import Unit
from evo.tools import file_interface
from scipy.spatial.transform import Rotation

from monocarta.evaluate import (
    Trajectory,
    evaluate_trajectory,
    read_tum_trajectory,
    write_tum_trajectory,
)
from monocarta.geometry import invert_pose, make_pose
from synthetic import make_trajectory


def drifting_copy(reference: Trajectory) -> Trajectory:
    """Random-walk drift, seen in a rotated and scaled world frame."""
    rng = np.random.default_rng(0)
    poses_wc = invert_pose(reference.poses_cw)
    drift = np.cumsum(rng.normal(0, 0.004, (len(poses_wc), 3)), axis=0)
    turn = Rotation.from_rotvec(np.cumsum(rng.normal(0, 0.002, (len(poses_wc), 3)), axis=0))
    R_new_w = Rotation.from_euler("xyz", [1, 2, 3]).as_matrix()
    centers = 0.4 * (poses_wc[:, :3, 3] + drift) @ R_new_w.T + [1.0, 2.0, 3.0]
    rotations = R_new_w @ poses_wc[:, :3, :3] @ turn.as_matrix()
    return Trajectory(reference.timestamps, invert_pose(make_pose(rotations, centers)))


def test_ate_and_rpe_match_evo(tmp_path):
    """Same settings: Sim(3) alignment, all pairs 30 frames apart (1 s at 30 Hz)."""
    reference = make_trajectory(300)
    write_tum_trajectory(tmp_path / "ref.txt", reference)
    write_tum_trajectory(tmp_path / "est.txt", drifting_copy(reference))
    ours = evaluate_trajectory(
        read_tum_trajectory(tmp_path / "ref.txt"), read_tum_trajectory(tmp_path / "est.txt")
    )

    evo_ref = file_interface.read_tum_trajectory_file(tmp_path / "ref.txt")
    evo_est = file_interface.read_tum_trajectory_file(tmp_path / "est.txt")
    evo_ref, evo_est = sync.associate_trajectories(evo_ref, evo_est)
    evo_est.align(evo_ref, correct_scale=True)

    def evo_rmse(metric: metrics.PE) -> float:
        metric.process_data((evo_ref, evo_est))
        return metric.get_statistic(metrics.StatisticsType.rmse)

    pairs = {"delta": 30, "delta_unit": Unit.frames, "all_pairs": True}
    translation, angle = (
        metrics.PoseRelation.translation_part,
        metrics.PoseRelation.rotation_angle_deg,
    )
    evo_ate = evo_rmse(metrics.APE(translation))
    evo_rpe_translation = evo_rmse(metrics.RPE(translation, **pairs))
    evo_rpe_rotation = evo_rmse(metrics.RPE(angle, **pairs))
    print(f"ATE {ours.ate_rmse:.6f} / evo {evo_ate:.6f} m")
    print(f"RPE {ours.rpe.translation_rmse:.6f} / evo {evo_rpe_translation:.6f} m")
    print(f"RPE {ours.rpe.rotation_rmse_deg:.6f} / evo {evo_rpe_rotation:.6f} deg")

    assert ours.ate_rmse > 0.001  # the drift is real, so agreement means something
    assert ours.ate_rmse == pytest.approx(evo_ate, rel=1e-6)
    assert ours.rpe.translation_rmse == pytest.approx(evo_rpe_translation, rel=1e-6)
    assert ours.rpe.rotation_rmse_deg == pytest.approx(evo_rpe_rotation, rel=1e-5)
