"""The webcam source with a fake camera. No real device is opened."""

import json
import runpy
import signal
import sys
import threading
import time

import cv2
import numpy as np
import pytest

from monocarta.paths import WORKSPACE as REPO
from monocarta.quickstart import config_for_webcam
from monocarta.sources import Frame
from monocarta.webcam import MAX_FAILED_READS, WebcamSource


class FakeCapture:
    """Delivers numbered images, but only as many as the test has released."""

    def __init__(self, released=1, opened=True, size=(64, 48), broken=False):
        self.available = threading.Semaphore(released)
        self.size, self.opened, self.broken = size, opened, broken
        self.reads = 0
        self.released = False
        self.settings = {}

    def isOpened(self):  # noqa: N802
        return self.opened

    def set(self, key, value):
        self.settings[key] = value

    def read(self):
        assert not self.released, "read after release"
        if self.broken or not self.available.acquire(timeout=0.02):
            return False, None
        self.reads += 1
        return True, np.full((self.size[1], self.size[0], 3), self.reads, np.uint8)

    def release(self):
        self.released = True

    def deliver(self, count):
        """Release images, and wait until the source has taken them all."""
        target = self.reads + count
        self.available.release(count)
        wait_for(lambda: self.reads == target)
        time.sleep(0.02)  # the last image is on its way from read() to its place


def wait_for(condition, seconds=5):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.001)


def open_source(capture, **options):
    return WebcamSource(open_capture=lambda device: capture, **options)


def test_only_the_newest_image_is_processed_and_drops_are_counted():
    capture = FakeCapture()
    source = open_source(capture)  # image 1 tells the size
    frames = iter(source)
    threading.Timer(0.05, capture.available.release).start()
    first = next(frames)
    assert first.image[0, 0, 0] == 2
    capture.deliver(5)  # images 3 to 7 arrive while image 2 is processed
    second = next(frames)
    assert second.image[0, 0, 0] == 7
    assert source.dropped == 4
    capture.deliver(1)
    assert next(frames).image[0, 0, 0] == 8
    assert source.dropped == 4
    assert (first.index, second.index) == (0, 1)
    assert first.timestamp == 0.0 < second.timestamp
    frames.close()
    assert capture.released


def test_stop_ends_a_waiting_source_and_releases_the_camera(monkeypatch):
    monkeypatch.setattr("monocarta.webcam.MAX_FAILED_READS", 10**9)  # a slow camera, not a dead one
    capture = FakeCapture()
    source = open_source(capture)
    threading.Timer(0.1, source.stop).start()
    assert list(source) == []
    assert capture.released
    assert source.failure is None
    source.stop()  # again is harmless
    with pytest.raises(RuntimeError, match="only once"):
        next(iter(source))


def test_an_unplugged_camera_ends_the_run_with_an_explanation():
    capture = FakeCapture(released=3)
    source = open_source(capture)
    frames = list(source)
    assert 1 <= len(frames) <= 2
    assert frames[-1].image[0, 0, 0] == 3  # the last image is not lost
    assert "stopped delivering" in source.failure
    assert capture.released


def test_missing_and_silent_cameras_are_reported():
    capture = FakeCapture(opened=False)
    with pytest.raises(ValueError, match="cannot open camera"):
        open_source(capture)
    assert capture.released
    capture = FakeCapture(broken=True)
    with pytest.raises(ValueError, match="delivers no images"):
        open_source(capture)
    assert capture.released
    assert MAX_FAILED_READS > 1


def test_size_and_config():
    capture = FakeCapture(released=2, size=(1920, 1080))
    source = open_source(capture, capture_size=(1920, 1080))
    assert capture.settings[cv2.CAP_PROP_FRAME_WIDTH] == 1920
    config = config_for_webcam(0, *source.capture_size)
    assert config["camera_source"] == "guessed"
    source.width = config["source"]["width"]
    frame = next(iter(source))
    assert isinstance(frame, Frame)
    camera = config["camera"]
    assert frame.image.shape[:2] == (camera["height"], camera["width"]) == (540, 960)
    source.stop()


def test_ctrl_c_still_exports(tmp_path, monkeypatch, capsys):
    """The real program with a fake camera, interrupted while it runs."""

    class EndlessCapture(FakeCapture):
        def read(self):
            time.sleep(0.005)
            self.reads += 1
            if self.reads == 40:
                signal.raise_signal(signal.SIGINT)
            return True, np.zeros((240, 320, 3), np.uint8)

    capture = EndlessCapture()
    defaults = list(WebcamSource.__init__.__defaults__)
    defaults[defaults.index(cv2.VideoCapture)] = lambda device: capture
    monkeypatch.setattr(WebcamSource.__init__, "__defaults__", tuple(defaults))
    arguments = ["run_slam.py", "--webcam", "--export", "--output", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", arguments)
    before = signal.getsignal(signal.SIGINT)
    try:
        runpy.run_path(str(REPO / "apps" / "run_slam.py"), run_name="__main__")
    finally:
        signal.signal(signal.SIGINT, before)
    printed = capsys.readouterr().out
    assert "WARNING: The camera is guessed" in printed
    assert "dropped frames" in printed
    metadata = json.loads((tmp_path / "metadata.json").read_text())
    assert metadata["frames"]["total"] >= 1
    assert metadata["frames"]["dropped"] >= 0
    assert metadata["config"]["source"]["type"] == "webcam"
    assert (tmp_path / "frames.csv").exists()
    assert capture.released
