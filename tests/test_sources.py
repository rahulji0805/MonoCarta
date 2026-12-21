import logging
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from monocarta.config import load_config
from monocarta.sources import (
    ImageFolderSource,
    TumRgbdSource,
    VideoSource,
    make_source,
    next_timestamp,
)

REPO = Path(__file__).parents[1]
FR1_XYZ = REPO / "data" / "rgbd_dataset_freiburg1_xyz"
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def write_images(folder: Path, names: list[str]) -> None:
    """Image k is filled with the gray value 10 * k, so tests can check the order."""
    folder.mkdir(parents=True, exist_ok=True)
    for k, name in enumerate(names):
        cv2.imwrite(str(folder / name), np.full((8, 12, 3), 10 * k, np.uint8))


def ffmpeg(*args: str | Path) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)


@pytest.fixture
def variable_rate_video(tmp_path):
    """Frames at 0, 100, 133, 333 and 400 ms: nothing like a constant frame rate."""
    write_images(tmp_path / "in", [f"{k}.png" for k in range(5)])
    video = tmp_path / "vfr.mp4"
    # The image reader works on a 40 ms grid, so set exact times on a 1 ms time base.
    times = "eq(N,1)*100+eq(N,2)*133+eq(N,3)*333+eq(N,4)*400"
    ffmpeg(
        *("-i", tmp_path / "in" / "%d.png", "-fps_mode", "passthrough"),
        *("-vf", f"scale=64:48,settb=1/1000,setpts='{times}'", "-enc_time_base", "1/1000"),
        *("-video_track_timescale", "1000", "-pix_fmt", "yuv420p", video),
    )
    return video


# --- Video ---


@needs_ffmpeg
def test_video_uses_stored_variable_timestamps(variable_rate_video, caplog):
    times = [frame.timestamp for frame in VideoSource(variable_rate_video)]
    np.testing.assert_allclose(times, [0.0, 0.1, 0.133, 0.333, 0.4], atol=0.002)
    assert caplog.records == []


@needs_ffmpeg
def test_video_can_be_iterated_twice(variable_rate_video):
    source = VideoSource(variable_rate_video)
    assert [f.index for f in source] == [f.index for f in source]


@needs_ffmpeg
@pytest.mark.parametrize("degrees", [90, 180, 270])
def test_video_rotation_metadata_is_applied(tmp_path, degrees):
    """The rotated file must decode to the upright image, not only to the right size."""
    image = np.zeros((48, 64, 3), np.uint8)
    image[:24, :32] = 255  # bright top-left corner
    cv2.imwrite(str(tmp_path / "image.png"), image)
    plain, tagged = tmp_path / "plain.mp4", tmp_path / "tagged.mp4"
    ffmpeg("-loop", "1", "-i", tmp_path / "image.png", "-t", "0.2", "-pix_fmt", "yuv420p", plain)
    ffmpeg("-display_rotation", str(degrees), "-i", plain, "-c", "copy", tagged)

    frame = next(iter(VideoSource(tagged))).image
    # -display_rotation is counterclockwise, and so is np.rot90.
    expected = np.rot90(image, k=degrees // 90)
    assert frame.shape == expected.shape
    assert np.abs(frame.astype(int) - expected).mean() < 10


def test_stored_timestamp_wins_over_fps():
    assert next_timestamp(0.05, 0.0, fps=30.0) == (0.05, False)


@pytest.mark.parametrize("stored", [0.0, 1.0, 0.5, np.nan])
def test_bad_timestamp_falls_back_to_fps(stored):
    timestamp, used_fps = next_timestamp(stored, 1.0, fps=25.0)
    assert (timestamp, used_fps) == (pytest.approx(1.04), True)


@pytest.mark.parametrize("fps", [0.0, np.nan, np.inf, -1.0])
def test_no_timestamp_and_no_fps_raises(fps):
    with pytest.raises(ValueError, match="frame rate"):
        next_timestamp(0.0, 1.0, fps)


class FakeCapture:
    """A video whose container has no timestamps: OpenCV then reports 0 for every frame."""

    def __init__(self, _path):
        self.frames_left = 4

    def isOpened(self):  # noqa: N802 (OpenCV name)
        return True

    def set(self, _prop, _value):
        return True

    def get(self, prop):
        return {cv2.CAP_PROP_FPS: 20.0, cv2.CAP_PROP_POS_MSEC: 0.0}[prop]

    def read(self):
        self.frames_left -= 1
        return self.frames_left >= 0, np.zeros((2, 2, 3), np.uint8)

    def release(self):
        pass


def test_video_without_timestamps_uses_fps_and_warns_once(tmp_path, monkeypatch, caplog):
    (tmp_path / "video.avi").touch()
    monkeypatch.setattr(cv2, "VideoCapture", FakeCapture)
    with caplog.at_level(logging.WARNING):
        times = [frame.timestamp for frame in VideoSource(tmp_path / "video.avi")]
    np.testing.assert_allclose(times, [0.0, 0.05, 0.10, 0.15])
    assert len(caplog.records) == 1
    assert "not increasing at frame 1" in caplog.text


def test_missing_or_broken_video_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        VideoSource(tmp_path / "none.mp4")
    (tmp_path / "broken.mp4").write_bytes(b"not a video")
    with pytest.raises(ValueError):
        list(VideoSource(tmp_path / "broken.mp4"))


# --- Image folder ---


def test_image_folder_uses_natural_order_and_fps(tmp_path):
    write_images(tmp_path, ["1.png", "2.png", "10.png"])
    (tmp_path / "notes.txt").write_text("ignored")
    frames = list(ImageFolderSource(tmp_path, fps=10.0))
    assert [int(f.image[0, 0, 0]) for f in frames] == [0, 10, 20]
    np.testing.assert_allclose([f.timestamp for f in frames], [0.0, 0.1, 0.2])


def test_image_folder_errors(tmp_path):
    with pytest.raises(ValueError, match="no images"):
        ImageFolderSource(tmp_path, fps=30.0)
    (tmp_path / "bad.png").write_bytes(b"broken")
    with pytest.raises(ValueError, match="cannot read"):
        list(ImageFolderSource(tmp_path, fps=30.0))
    with pytest.raises(ValueError, match="fps"):
        ImageFolderSource(tmp_path, fps=0.0)


# --- TUM RGB-D ---


def test_tum_source_reads_rgb_list(tmp_path):
    write_images(tmp_path / "rgb", ["a.png", "b.png"])
    (tmp_path / "rgb.txt").write_text("# header\n100.25 rgb/a.png\n100.5 rgb/b.png\n")
    frames = list(TumRgbdSource(tmp_path))
    assert [(f.index, f.timestamp) for f in frames] == [(0, 100.25), (1, 100.5)]
    assert frames[1].image.shape == (8, 12, 3)
    assert frames[1].image[0, 0, 0] == 10


@pytest.mark.dataset
@pytest.mark.skipif(not FR1_XYZ.is_dir(), reason="run scripts/download_tum.sh fr1_xyz")
def test_real_fr1_xyz(monkeypatch):
    monkeypatch.chdir(REPO)  # config paths are relative to the working directory
    source = make_source(load_config("configs/tum_fr1_xyz.yaml")["source"])
    frame = next(iter(source))
    assert frame.image.shape == (480, 640, 3)
    assert len(source.entries) == 798
    assert all(path.is_file() for _, path in source.entries)
    assert np.all(np.diff([timestamp for timestamp, _ in source.entries]) > 0)


# --- Config ---


def test_make_source_from_config(tmp_path):
    write_images(tmp_path, ["1.png"])
    source = make_source({"type": "image_folder", "path": tmp_path, "fps": 30})
    assert len(list(source)) == 1
    with pytest.raises(ValueError, match="unknown source type"):
        make_source({"type": "webcam", "path": "0"})


def test_config_must_be_a_mapping(tmp_path):
    (tmp_path / "bad.yaml").write_text("- a\n- b\n")
    with pytest.raises(ValueError, match="mapping"):
        load_config(tmp_path / "bad.yaml")
