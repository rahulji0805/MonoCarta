import os
import subprocess
import sys

import cv2
import numpy as np
import pytest

from monocarta import profiles
from monocarta.camera import Camera
from monocarta.config import load_config
from monocarta.export import camera_source
from monocarta.paths import WORKSPACE as REPO
from monocarta.profiles import (
    list_profiles,
    load_profile,
    save_profile,
    scale_camera,
    use_profile,
)
from monocarta.quickstart import config_for_video

CAMERA = Camera(1500.0, 1510.0, 955.0, 545.0, 1920, 1080, (0.1, -0.2, 0.001, 0.002, 0.05))


def write_video(path, size, frames=2):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, size)
    for _ in range(frames):
        writer.write(np.zeros((size[1], size[0], 3), np.uint8))
    writer.release()
    return path


def test_save_load_and_list(tmp_path):
    save_profile("my phone 1x", CAMERA, 0.41, tmp_path)
    save_profile("Kamera-2", CAMERA, 1.5, tmp_path)
    profile = load_profile("my phone 1x", tmp_path)
    assert profile.camera == CAMERA
    assert profile.rms_error == 0.41
    assert "1920x1080, RMS 0.41 px, 20" in profile.describe()
    assert [p.name for p in list_profiles(tmp_path)] == ["Kamera-2", "my phone 1x"]
    assert list_profiles(tmp_path / "missing") == []


def test_a_profile_is_not_overwritten_by_accident(tmp_path):
    save_profile("phone", CAMERA, 0.4, tmp_path)
    with pytest.raises(FileExistsError, match="already"):
        save_profile("phone", CAMERA, 0.9, tmp_path)
    assert load_profile("phone", tmp_path).rms_error == 0.4
    save_profile("phone", CAMERA, 0.9, tmp_path, overwrite=True)
    assert load_profile("phone", tmp_path).rms_error == 0.9


@pytest.mark.parametrize("name", ["", "../evil", "a/b", ".hidden", "a\\b", " x", "x "])
def test_names_cannot_leave_the_folder(tmp_path, name):
    with pytest.raises(ValueError, match="cannot be a profile name"):
        save_profile(name, CAMERA, 0.4, tmp_path)


def test_missing_and_damaged_profiles(tmp_path):
    save_profile("good", CAMERA, 0.4, tmp_path)
    (tmp_path / "bad.yaml").write_text("camera: {fx: 1}")
    (tmp_path / "empty.yaml").write_text("")
    with pytest.raises(FileNotFoundError, match="known profiles: bad, empty, good"):
        load_profile("other", tmp_path)
    for name in ("bad", "empty"):
        with pytest.raises(ValueError, match="not a valid camera profile"):
            load_profile(name, tmp_path)
    assert [p.name for p in list_profiles(tmp_path)] == ["good"]


@pytest.mark.parametrize("size", [(960, 540), (3840, 2160), (1280, 720), (853, 480)])
def test_scaled_camera_sees_the_same_picture(size):
    """A point must land on the same spot of the picture, measured from the image corner."""
    scaled = scale_camera(CAMERA, *size)
    points = np.array([[0.1, 0.2, 1.0], [-0.4, 0.1, 1.3]])
    before = (CAMERA.project(points) + 0.5) / [CAMERA.width, CAMERA.height]
    after = (scaled.project(points) + 0.5) / [scaled.width, scaled.height]
    np.testing.assert_allclose(before, after, atol=1e-12)
    assert scaled.dist_coeffs == CAMERA.dist_coeffs
    assert scale_camera(CAMERA, 1920, 1080) is CAMERA


def test_other_aspect_ratios_are_refused():
    with pytest.raises(ValueError, match=r"1920x1080, .* 640x480: the aspect ratio differs"):
        scale_camera(CAMERA, 640, 480)
    with pytest.raises(ValueError, match="turned by 90 degrees"):
        scale_camera(CAMERA, 540, 960)


def test_config_with_a_profile(tmp_path):
    save_profile("phone", CAMERA, 0.4, tmp_path)
    profile = load_profile("phone", tmp_path)
    video = write_video(tmp_path / "video.avi", (1920, 1080))
    config = config_for_video(video, profile)
    assert camera_source(config) == "calibrated"
    assert config["camera_profile"] == "phone"
    assert (config["camera"]["width"], config["camera"]["fx"]) == (960, 750.0)
    assert camera_source(config_for_video(video)) == "guessed"
    original = load_config(REPO / "configs" / "phone_desk.yaml")
    changed = use_profile(original, profile, 960, 540)
    assert changed["source"] == original["source"]
    assert original["camera"]["fx"] == 928.8  # the original is not changed


def test_command_line_warns_about_a_guess_and_explains_errors(tmp_path):
    def run(*arguments):
        command = [sys.executable, "apps/run_slam.py", "--output", str(tmp_path / "out")]
        return subprocess.run([*command, *arguments], cwd=REPO, capture_output=True, text=True)

    video = write_video(tmp_path / "video.avi", (320, 240))
    done = run("--video", str(video))
    assert done.returncode == 0, done.stderr
    assert "WARNING: The camera is guessed" in done.stdout
    done = run("--video", str(video), "--camera", "does not exist")
    assert done.returncode == 1
    assert done.stderr.startswith("error: no camera profile 'does not exist'")


def test_a_file_name_that_the_terminal_cannot_print_does_not_stop_the_run(tmp_path):
    """Windows gives a pipe an 8-bit encoding, which has no letters of most languages."""
    video = write_video(tmp_path / "video.avi", (320, 240))
    output = tmp_path / "मेरा_कमरा"
    command = [sys.executable, "-m", "monocarta.commands.run_slam", "--video", str(video)]
    done = subprocess.run(
        [*command, "--export", "--output", str(output)],
        env={**os.environ, "PYTHONIOENCODING": "cp1252"},
        capture_output=True,
        encoding="cp1252",
    )
    assert done.returncode == 0, done.stderr
    assert "\\u092e" in done.stdout  # the first letter, escaped
    assert (output / "metadata.json").is_file()  # written after the first path is printed


def test_an_empty_list_says_how_to_make_a_profile(monkeypatch, capsys):
    monkeypatch.setattr(profiles, "list_profiles", lambda: [])
    profiles.print_profiles()
    assert "--save NAME" in capsys.readouterr().out
