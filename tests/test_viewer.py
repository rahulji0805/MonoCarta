"""The viewer writes to a file here, so no window is needed."""

import numpy as np
import pytest

pytest.importorskip("rerun")

from monocarta.matching import DescriptorMatcher  # noqa: E402
from monocarta.sources import Frame  # noqa: E402
from monocarta.system import Slam  # noqa: E402
from monocarta.viewer import RerunViewer  # noqa: E402
from synthetic import CAMERA, SyntheticExtractor, image_of, make_scene  # noqa: E402


def test_tracking_and_loss_are_logged(tmp_path):
    import rerun as rr

    scene = make_scene(num_points=600, num_frames=80, noise_px=0.5)
    slam = Slam(CAMERA, SyntheticExtractor(scene, range(70, 80)), DescriptorMatcher())
    path = tmp_path / "run.rrd"
    viewer = RerunViewer(slam.camera, path)
    for m, t in enumerate(scene.trajectory.timestamps):
        result = slam.process(Frame(m, t, image_of(m)))
        viewer.show(result, slam.map, np.zeros((480, 640, 3), np.uint8))
    rr.disconnect()
    data = path.read_bytes()
    for name in (b"tracking/inliers", b"tracking/state/reason", b"feed/rejected", b"too few key"):
        assert name in data


def test_the_saved_map_replaces_the_last_one(tmp_path):
    import rerun as rr

    scene = make_scene(num_points=600, num_frames=80, noise_px=0.5)
    slam = Slam(CAMERA, SyntheticExtractor(scene), DescriptorMatcher())
    for m, t in enumerate(scene.trajectory.timestamps):
        slam.process(Frame(m, t, image_of(m)))
    path = tmp_path / "run.rrd"
    viewer = RerunViewer(slam.camera, path)
    viewer.show_other_map(slam.map, None, slam.trajectory().centers_w)
    rr.disconnect()
    data = path.read_bytes()
    for name in (b"map/world/points", b"map/world/path", b"map/world/keyframes/0"):
        assert name in data
