"""The start screen, built in a hidden window. Skipped where no window can be opened."""

import time

import pytest

from monocarta import app
from monocarta.camera import Camera
from monocarta.profiles import save_profile
from monocarta.quickstart import GUESSED_CAMERA

tk = pytest.importorskip("tkinter", exc_type=ImportError)


@pytest.fixture
def screen(tmp_path, monkeypatch):
    save_profile("phone", Camera(700, 700, 479.5, 269.5, 960, 540), 0.3, tmp_path)
    real = app.list_profiles
    monkeypatch.setattr(app, "list_profiles", lambda: real(tmp_path))
    monkeypatch.setattr(app, "available_examples", lambda: {"Example": tmp_path / "e.yaml"})
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    root.withdraw()
    screen = app.StartScreen(root)
    yield screen
    root.destroy()


def test_warning_appears_only_for_a_guessed_camera(screen, tmp_path):
    assert screen.note.get() == ""
    assert str(screen.camera_box["state"]) == "disabled"  # examples have their own camera
    screen.use_video(tmp_path / "video.mp4")
    assert screen.note.get().startswith(GUESSED_CAMERA)
    assert screen.camera_box["values"] == (app.NO_PROFILE, "phone")
    screen.camera.set("phone")
    screen._choose_camera()
    assert screen.note.get() == ""
    screen.use_video(tmp_path / "other.mp4")  # the chosen profile stays
    assert screen.camera.get() == "phone"
    screen._use_example()
    assert screen.camera.get() == app.EXAMPLE_CAMERA
    assert screen.note.get() == ""


def test_options_follow_each_other(screen, tmp_path):
    screen.has_mesh = True
    screen.use_video(tmp_path / "video.mp4")
    states = {n: str(box["state"]) for n, box in screen.switch_boxes.items()}
    assert set(states.values()) == {"normal"}
    screen.switches["export"].set(False)
    screen._set_running(False)
    states = {n: str(box["state"]) for n, box in screen.switch_boxes.items()}
    assert states.pop("export") == "normal"
    assert set(states.values()) == {"disabled"}
    screen.switches["export"].set(True)
    screen.has_gpu = False  # no detailed view, so no mesh
    screen._set_running(False)
    assert str(screen.switch_boxes["mesh"]["state"]) == "disabled"
    assert str(screen.folder_button["state"]) == "disabled"  # nothing has run yet


FAKE_PROGRAM = """
import sys
print("initialized at frame 3 with 100 points")
if {fail}:
    print("run_slam.py: error: the disk is full")
    raise SystemExit(1)
if sys.stdin.readline().strip() == "stop":
    print("saved")
"""


@pytest.mark.parametrize("fail", [False, True])
def test_stop_saves_and_errors_are_explained(screen, tmp_path, monkeypatch, fail):
    """A small program stands in for SLAM; the real pipes and messages are used."""
    real = app.subprocess.Popen
    program = FAKE_PROGRAM.format(fail=fail)
    seen = []

    def popen(command, **options):
        seen.append(command)
        return real([command[0], "-u", "-c", program], **options)

    monkeypatch.setattr(app.subprocess, "Popen", popen)
    monkeypatch.setattr(app, "can_use_learned_features", lambda: False)
    monkeypatch.setattr(app, "OUTPUT", tmp_path / "runs")
    config = tmp_path / "e.yaml"
    config.write_text("source: {type: video, path: v.mp4}\nfrontend: {type: orb}\n")
    screen._start()
    if not fail:
        wait(screen, lambda: screen.process is not None)
        screen._stop()
    wait(screen, lambda: screen.started_at is None)
    assert "--export" in seen[0] and "--detailed" not in seen[0]
    log = (screen.results / "log.txt").read_text()
    assert "initialized" in log
    assert screen.elapsed.get().startswith("Elapsed 0:")
    assert str(screen.folder_button["state"]) == "normal"
    if fail:
        assert "the disk is full" in screen.status.get()
    else:
        assert "saved" in log and "Stopped" in screen.status.get()


def wait(screen, condition):
    end = time.monotonic() + 20
    while not condition():
        assert time.monotonic() < end, "timed out"
        screen.root.update()
        time.sleep(0.01)
