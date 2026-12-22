"""The start screen, built in a hidden window. Skipped where no window can be opened."""

import tkinter as tk

import pytest

from monocarta import app
from monocarta.camera import Camera
from monocarta.profiles import save_profile
from monocarta.quickstart import GUESSED_CAMERA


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
    assert screen.note.get() == GUESSED_CAMERA
    assert screen.camera_box["values"] == (app.NO_PROFILE, "phone")
    screen.camera.set("phone")
    screen._choose_camera()
    assert screen.note.get() == ""
    screen.use_video(tmp_path / "other.mp4")  # the chosen profile stays
    assert screen.camera.get() == "phone"
    screen._use_example()
    assert screen.camera.get() == app.EXAMPLE_CAMERA
    assert screen.note.get() == ""
