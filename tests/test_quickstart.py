from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pytest

from monocarta.camera import Camera
from monocarta.quickstart import (
    RunOptions,
    available_examples,
    choose_frontend,
    config_for_video,
    describe_progress,
    explain_failure,
    results_folder,
)
from monocarta.sources import make_source


@pytest.mark.parametrize("size", [(1920, 1080), (1080, 1920), (640, 480), (1279, 719)])
def test_guessed_camera_fits_the_frames_the_source_delivers(tmp_path, size):
    path = tmp_path / "video.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, size)
    for _ in range(2):
        writer.write(np.zeros((size[1], size[0], 3), np.uint8))
    writer.release()
    config = config_for_video(path)
    camera = Camera(**config["camera"])
    image = next(iter(make_source(config["source"]))).image
    assert image.shape[:2] == (camera.height, camera.width)
    assert max(image.shape[:2]) <= 960


def test_missing_video_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        config_for_video(tmp_path / "none.mp4")


def test_frontend_follows_the_hardware():
    learned = {"type": "aliked_lightglue"}
    assert choose_frontend({}, True)["frontend"] == learned
    assert choose_frontend({"frontend": learned}, False)["frontend"] == {"type": "orb"}
    assert choose_frontend({"frontend": {"type": "orb"}}, True)["frontend"] == {"type": "orb"}


def test_only_examples_with_data_are_offered(tmp_path):
    (tmp_path / "configs").mkdir()
    for name in ("tum_fr1_xyz", "tum_fr1_desk"):
        text = f"source: {{type: tum_rgbd, path: data/{name}}}"
        (tmp_path / "configs" / f"{name}.yaml").write_text(text)
    (tmp_path / "data" / "tum_fr1_xyz").mkdir(parents=True)
    assert [p.name for p in available_examples(tmp_path).values()] == ["tum_fr1_xyz.yaml"]


def test_progress_is_readable():
    line = "frame   100  TRACKING        12 keyframes    1738 points    42.0 ms"
    assert describe_progress(line) == "Frame 100: tracking, 1738 map points"
    assert "97%" in describe_progress("tracked frames   646/663")
    assert "427,525 points" in describe_progress("detailed view    427525 points in 20 s")
    assert describe_progress("local BA         96.5 ms per keyframe") is None


def test_options_without_effect_are_left_out():
    nothing = RunOptions(clean_outliers=True, voxel=True, mesh=True).arguments()
    assert not {"--export", "--clean-outliers", "--voxel", "--mesh"} & set(nothing)
    no_gpu = RunOptions(export=True, mesh=True, voxel=True).arguments()
    assert {"--export", "--voxel"} <= set(no_gpu)
    assert "--mesh" not in no_gpu
    assert "--mesh" in RunOptions(detailed=True, export=True, mesh=True).arguments()


def test_every_run_gets_a_new_folder(tmp_path):
    now = datetime(2026, 1, 2, 3, 4, 5)
    first = results_folder(Path("my video (1).mp4"), tmp_path, now)
    assert first.name == "my_video_1-20260102-030405"
    first.mkdir()
    assert results_folder(Path("my video (1).mp4"), tmp_path, now).name.endswith("-2")


def test_failures_are_explained():
    assert explain_failure(["x\n", "run_slam.py: error: no camera\n", "later\n"]) == "no camera"
    from_module = "python3 -m monocarta.commands.run_slam: error: no camera\n"
    assert explain_failure([from_module]) == "no camera"
    assert explain_failure(["Traceback\n", "ValueError: bad size\n", "\n"]) == "bad size"
    assert "without a message" in explain_failure([])
