import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from monocarta.evaluate import evaluate_trajectory
from monocarta.geometry import Sim3, apply_sim3, invert_pose
from monocarta.loop import (
    LoopConfig,
    PoseGraph,
    invert_sim3,
    optimize_pose_graph,
    pose_graph_residual,
)
from monocarta.matching import DescriptorMatcher
from monocarta.sources import Frame
from monocarta.system import Slam
from synthetic import CAMERA, SyntheticExtractor, image_of, make_ring_scene, make_trajectory


def graph_from(scales, rotations, translations, first, second) -> PoseGraph:
    """Edges measured exactly from the given S_iw."""
    s = scales[first] / scales[second]
    R = rotations[first] @ np.swapaxes(rotations[second], 1, 2)
    t = translations[first] - s[:, None] * np.einsum("eij,ej->ei", R, translations[second])
    return PoseGraph(first, second, s, R, t, fixed=0)


def random_similarities(count=8, seed=0):
    rng = np.random.default_rng(seed)
    return (
        rng.uniform(0.5, 2, count),
        Rotation.random(count, rng=rng).as_matrix(),
        rng.normal(size=(count, 3)),
    )


def test_invert_sim3():
    S = Sim3(2.5, Rotation.from_euler("xyz", [1, 2, 3]).as_matrix(), np.array([1.0, -2, 3]))
    points = np.random.default_rng(0).normal(size=(5, 3))
    np.testing.assert_allclose(apply_sim3(invert_sim3(S), apply_sim3(S, points)), points)


def test_residual_is_zero_for_consistent_edges_and_not_otherwise():
    scales, rotations, translations = random_similarities()
    graph = graph_from(scales, rotations, translations, np.array([0, 1, 5]), np.array([1, 4, 2]))
    residual = pose_graph_residual(graph, scales, rotations, translations)
    np.testing.assert_allclose(residual, 0, atol=1e-12)
    larger = scales.copy()
    larger[4] *= 2
    residual = pose_graph_residual(graph, larger, rotations, translations)
    assert residual[1, 6] == pytest.approx(np.log(2))
    np.testing.assert_allclose(residual[[0, 2]], 0, atol=1e-12)


def test_pose_graph_spreads_the_drift():
    """Odometry with growing scale, plus one exact loop edge, must return to the truth."""
    truth = make_trajectory(30).poses_cw
    count = len(truth)
    drift = np.exp(np.linspace(0, 0.3, count))
    motion = truth[1:] @ invert_pose(truth[:-1])
    motion[:, :3, 3] *= drift[1:, None]
    drifted = [truth[0]]
    for step in motion:
        drifted.append(step @ drifted[-1])
    drifted = np.array(drifted)

    first, second = np.arange(count - 1), np.arange(1, count)
    relative = drifted[first] @ invert_pose(drifted[second])
    # In drifted units the last camera is larger by its drift.
    loop = truth[-1] @ invert_pose(truth[0])
    graph = PoseGraph(
        first=np.r_[first, count - 1],
        second=np.r_[second, 0],
        scales=np.r_[np.ones(count - 1), drift[-1]],
        rotations=np.concatenate([relative[:, :3, :3], loop[None, :3, :3]]),
        translations=np.vstack([relative[:, :3, 3], drift[-1] * loop[:3, 3]]),
        fixed=0,
    )
    scales, rotations, translations = optimize_pose_graph(graph, drifted)

    def centers(R, t, s):
        return -np.einsum("nji,nj->ni", R, t) / s[:, None]

    def error(c):
        return np.linalg.norm(c - invert_pose(truth)[:, :3, 3], axis=1).max()

    before = error(invert_pose(drifted)[:, :3, 3])
    assert error(centers(rotations, translations, scales)) < 0.35 * before
    assert scales[-1] == pytest.approx(drift[-1], rel=0.1)


@pytest.fixture(scope="module")
def ring_runs():
    """A camera turning full circle in a room, with loop closure on and off."""
    scene = make_ring_scene()
    results = {}
    for enabled in (True, False):
        slam = Slam(
            CAMERA,
            SyntheticExtractor(scene),
            DescriptorMatcher(),
            loop_config=LoopConfig(enabled=enabled),
        )
        for m, t in enumerate(scene.trajectory.timestamps):
            slam.process(Frame(m, t, image_of(m)))
        results[enabled] = slam, evaluate_trajectory(scene.trajectory, slam.trajectory())
    return results


def test_loop_closure_reduces_drift(ring_runs):
    slam, with_loop = ring_runs[True]
    _, without_loop = ring_runs[False]
    assert len(slam.loop_closer.closed) >= 1
    assert with_loop.ate_rmse < 0.6 * without_loop.ate_rmse
    assert with_loop.tracked_percent > 90


def test_loop_joins_the_right_places(ring_runs):
    current, old = ring_runs[True][0].loop_closer.closed[0]
    poses = make_ring_scene().trajectory.poses_cw
    cosine = poses[current, 2, :3] @ poses[old, 2, :3]  # viewing directions
    assert cosine > np.cos(np.deg2rad(40))
