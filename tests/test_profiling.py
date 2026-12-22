import time

import numpy as np
import pytest

from monocarta.matching import DescriptorMatcher
from monocarta.profiling import StageTimer, attach_timer
from monocarta.sources import Frame
from monocarta.system import Slam
from synthetic import CAMERA, SyntheticExtractor, image_of, make_scene


def run(profile, blank=range(0), frames=60):
    scene = make_scene(num_points=400, num_frames=frames, noise_px=0.5)
    slam = Slam(CAMERA, SyntheticExtractor(scene, blank), DescriptorMatcher())
    timer = attach_timer(slam) if profile else None
    for m, t in enumerate(scene.trajectory.timestamps):
        slam.process(Frame(m, t, image_of(m)))
    return slam, timer


def test_nested_stages_add_up():
    timer = StageTimer()
    with timer.stage("outer"):
        time.sleep(0.02)
        for _ in range(2):
            with timer.stage("inner"):
                time.sleep(0.02)
    assert timer.calls == {("outer",): 1, ("outer", "inner"): 2}
    assert timer.seconds["outer", "inner"] >= 0.04
    assert timer.own_seconds(("outer",)) == pytest.approx(
        timer.seconds[("outer",)] - timer.seconds["outer", "inner"]
    )
    assert sum(timer.by_name().values()) == pytest.approx(timer.seconds[("outer",)])


def test_a_stage_ends_when_an_error_leaves_it():
    timer = StageTimer()
    with pytest.raises(RuntimeError), timer.stage("a"):
        raise RuntimeError
    with timer.stage("b"):
        pass
    assert set(timer.seconds) == {("a",), ("b",)}


def test_profiling_covers_the_stages_and_does_not_change_the_result():
    plain, _ = run(profile=False)
    slam, timer = run(profile=True)
    np.testing.assert_array_equal(plain.trajectory().poses_cw, slam.trajectory().poses_cw)
    np.testing.assert_array_equal(plain.map.positions, slam.map.positions)
    assert timer.calls[("frame",)] == 60
    names = set(timer.by_name())
    assert {"feature extraction", "matching", "tracking", "mapping", "triangulation"} <= names
    assert {"bundle adjustment", "loop closure", "initialization"} <= names
    assert timer.table().splitlines()[1].startswith("frame")
    assert timer.report()["frame / mapping"]["calls"] == timer.calls["frame", "mapping"]


def test_the_timer_survives_a_discarded_map():
    """Every mapped keyframe is also checked for loops, by whichever loop closer is in use."""
    slam, timer = run(profile=True, blank=range(35, 38), frames=150)
    assert slam.initialized_at > 37  # there was a second map
    assert timer.calls["frame", "loop closure"] == timer.calls["frame", "mapping"]
    assert timer.calls["frame", "mapping"] > 1
