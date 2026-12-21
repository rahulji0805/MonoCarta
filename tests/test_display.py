import numpy as np
from scipy.spatial.transform import Rotation

from monocarta.display import fit_floor, is_isolated
from monocarta.geometry import invert_pose, transform_points
from monocarta.recorder import SceneRenderer, Snapshot, orbit_pose
from synthetic import CAMERA, make_trajectory


def test_fit_floor_levels_a_tilted_desk():
    rng = np.random.default_rng(0)
    desk = np.column_stack([rng.uniform(-1, 1, (400, 2)), rng.normal(0, 0.003, 400)])
    objects = rng.uniform([-0.5, -0.5, 0.05], [0.5, 0.5, 0.5], (150, 3))
    camera = np.array([[0.0, -1.0, 1.2], [0.2, -1.0, 1.1]])
    R = Rotation.from_euler("xyz", [40, -100, 25], degrees=True).as_matrix()
    world = np.vstack([desk, objects]) @ R.T + [3.0, 2.0, 1.0]
    T_display_w = fit_floor(world, camera @ R.T + [3.0, 2.0, 1.0])
    heights = transform_points(T_display_w, world)[:, 2]
    assert np.abs(heights[:400]).max() < 0.03
    assert heights[400:].min() > 0.02  # objects and cameras are above the desk
    np.testing.assert_allclose(T_display_w @ invert_pose(T_display_w), np.eye(4), atol=1e-12)


def test_isolated_points_are_found():
    cluster = np.random.default_rng(0).normal(0, 0.1, (200, 3))
    flags = is_isolated(np.vstack([cluster, [[5.0, 5.0, 5.0]]]))
    assert flags[-1] and flags[:-1].mean() < 0.1


def test_orbit_camera_sees_its_focus_in_the_centre():
    focus = np.array([1.0, 2.0, 0.5])
    for angle in (0, 90, 200):
        np.testing.assert_allclose(
            transform_points(orbit_pose(focus, 3.0, angle), focus[None])[0], [0, 0, 3], atol=1e-12
        )


def test_renderer_draws_near_points_over_far_ones():
    renderer = SceneRenderer(CAMERA, np.eye(4), np.zeros(3), 3.0)
    toward_viewer = invert_pose(orbit_pose(np.zeros(3), 3.0, 0))[:3, 3] / 3.0
    points = np.array([0.5 * toward_viewer, -0.5 * toward_viewer])
    empty = np.empty((0, 3))
    snapshot = Snapshot(
        image=np.zeros((480, 640, 3), np.uint8),
        status="TRACKING",
        T_cw=None,
        keypoints=np.empty((0, 2)),
        is_mapped=np.empty(0, bool),
        tracked_points=empty,
        points=points,
        colors=np.array([[255, 0, 0], [0, 255, 0]]),  # near red, far green (RGB)
        is_new=np.zeros(2, bool),
        display_points=empty,
        display_colors=empty,
        path=make_trajectory().centers_w,
        keyframe_poses=make_trajectory(3).poses_cw,
        milliseconds=1.0,
    )
    canvas = renderer.draw(snapshot, 0.0)
    assert canvas.shape == (720, 1280, 3)
    row, column = int(720 * 0.52), int(1280 * 0.55)
    np.testing.assert_array_equal(canvas[row, column], [0, 0, 255])  # BGR red
