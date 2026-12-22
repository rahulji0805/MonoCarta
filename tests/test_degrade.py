import cv2
import numpy as np
import pytest

from monocarta import degrade
from monocarta.degrade import (
    BLUR_LENGTHS,
    LIGHT_FACTORS,
    DegradedSource,
    darken,
    image_motion,
    motion_blur,
)
from monocarta.sources import Frame


def frames(image):
    return [Frame(0, 0.0, image), Frame(1, 0.1, image)]


def moving_frames(steps):
    """Views of a random texture. Each step (x, y) moves the image content by that many pixels."""
    noise = np.random.default_rng(0).integers(0, 256, (400, 400, 3), np.uint8)
    texture = cv2.normalize(cv2.GaussianBlur(noise, (0, 0), 3), None, 0, 255, cv2.NORM_MINMAX)
    corners = 120 - np.cumsum([(0, 0), *steps], axis=0)
    return [
        Frame(i, i / 30, texture[y : y + 160, x : x + 160].copy())
        for i, (x, y) in enumerate(corners)
    ]


def angle_error(angle, expected):
    """Difference in degrees modulo 180, because a blur line has no sign."""
    return abs((angle - expected + 90) % 180 - 90)


@pytest.fixture
def blur_angles(monkeypatch):
    """Records the angle of every blurred frame."""
    angles = []

    def record(image, length, angle_deg):
        angles.append(angle_deg)
        return motion_blur(image, length, angle_deg)

    monkeypatch.setattr(degrade, "motion_blur", record)
    return angles


def test_darker_levels_have_less_light_and_a_worse_signal():
    image = np.full((100, 100, 3), 200, np.uint8)
    levels = [
        next(iter(DegradedSource(frames(image), "dark", k))).image.astype(float) for k in range(5)
    ]
    means = [level.mean() for level in levels]
    assert means == sorted(means, reverse=True)
    signal_to_noise = [level.mean() / level.std() for level in levels[1:]]
    assert signal_to_noise == sorted(signal_to_noise, reverse=True)


def test_dark_noise_has_the_expected_size():
    """At white with factor f there are f * 2000 electrons, whose Poisson noise is the root."""
    noisy = darken(np.full((200, 200, 3), 255, np.uint8), 0.4, np.random.default_rng(0))
    electrons = (noisy / 255.0) ** 2.2 * 2000
    assert electrons.mean() == pytest.approx(800, rel=0.01)
    assert electrons.std() == pytest.approx(np.sqrt(800 + 16), rel=0.1)


@pytest.mark.parametrize("length", BLUR_LENGTHS[1:])
def test_blur_spreads_a_dot_along_a_line(length):
    image = np.zeros((101, 101, 3), np.uint8)
    image[50, 50] = 255
    rows, columns = np.nonzero(motion_blur(image, length, 0.0)[:, :, 0])
    assert np.ptp(rows) == 0
    assert abs(np.ptp(columns) + 1 - length) <= 1
    flat = np.full((50, 50, 3), 90, np.uint8)
    np.testing.assert_array_equal(motion_blur(flat, length, 33.0), flat)  # brightness is kept


def test_blur_of_an_edge_averages_linear_light():
    """Next to the edge, k of n equal kernel weights see white: k/n of the light, not of 255."""
    image = np.zeros((41, 80, 3), np.uint8)
    image[:, 40:] = 255
    row = motion_blur(image, 10, 0.0)[20, :, 0]
    dot = np.zeros((41, 41, 3), np.uint8)
    dot[20, 20] = 255
    n = np.count_nonzero(motion_blur(dot, 10, 0.0)[20, :, 0])
    expected = np.rint(255 * (np.arange(1, n) / n) ** (1 / 2.2))
    np.testing.assert_array_equal(row[(row > 0) & (row < 255)], expected)
    assert row[0] == 0
    assert row[-1] == 255


@pytest.mark.parametrize("shift", [(6, 0), (0, 6), (5, 5), (-5, 5), (6, -3)])
def test_blur_direction_follows_a_known_shift(shift, blur_angles):
    first, second = moving_frames([shift])
    grays = [cv2.cvtColor(f.image, cv2.COLOR_BGR2GRAY) for f in (first, second)]
    np.testing.assert_allclose(image_motion(*grays), shift, atol=0.3)
    list(DegradedSource([first, second], "blur", 2))
    expected = np.rad2deg(np.arctan2(shift[1], shift[0]))
    assert len(blur_angles) == 2  # the first frame uses the motion to the second
    assert all(angle_error(a, expected) < 3 for a in blur_angles)


def test_steady_motion_gives_a_steady_direction(blur_angles):
    list(DegradedSource(moving_frames([(4, 3)] * 8), "blur", 3))
    assert len(blur_angles) == 9
    assert all(angle_error(a, np.rad2deg(np.arctan2(3, 4))) < 3 for a in blur_angles)


def test_small_motion_keeps_the_last_clear_direction(blur_angles):
    list(DegradedSource(moving_frames([(0, 6), (0, 0), (6, 0)]), "blur", 2))
    assert all(angle_error(a, 90) < 3 for a in blur_angles[:3])
    assert blur_angles[2] == blur_angles[1]
    assert angle_error(blur_angles[3], 0) < 3


def test_blur_is_horizontal_without_any_motion(blur_angles):
    still = moving_frames([(0, 0)])
    assert len(list(DegradedSource(still, "blur", 2))) == 2
    assert len(list(DegradedSource(still[:1], "blur", 2))) == 1  # a single frame is not lost
    assert blur_angles == [0.0, 0.0, 0.0]
    assert list(DegradedSource([], "blur", 2)) == []


def test_blur_is_the_same_on_every_pass():
    clean = moving_frames([(0, 0), (0, 6), (6, 0), (0, 0)])  # ends with another direction
    source = DegradedSource(clean, "blur", 3)
    first, again = list(source), list(source)
    other = list(DegradedSource(clean, "blur", 3, seed=5))
    assert [f.index for f in first] == [0, 1, 2, 3, 4]
    assert [f.timestamp for f in first] == [f.timestamp for f in clean]
    for a, b, c in zip(first, again, other, strict=True):
        np.testing.assert_array_equal(a.image, b.image)
        np.testing.assert_array_equal(a.image, c.image)


def test_only_blur_computes_the_image_motion(monkeypatch):
    def fail(*_):
        raise AssertionError("optical flow was computed")

    monkeypatch.setattr(degrade, "image_motion", fail)
    clean = moving_frames([(6, 0)])
    for kind in ("dark", "blur"):
        for frame, original in zip(DegradedSource(clean, kind, 0), clean, strict=True):
            np.testing.assert_array_equal(frame.image, original.image)
    list(DegradedSource(clean, "dark", 2))
    with pytest.raises(AssertionError, match="optical flow"):
        list(DegradedSource(clean, "blur", 1))


def test_darken_is_unchanged():
    """Values recorded before the blur was changed; the published low light results use them."""
    image = np.arange(0, 240, 10, dtype=np.uint8).reshape(2, 4, 3)
    expected = [
        [[0, 18, 20], [16, 19, 36], [35, 46, 52], [63, 66, 75]],
        [[77, 86, 95], [94, 105, 111], [113, 124, 134], [139, 146, 152]],
    ]
    np.testing.assert_array_equal(darken(image, 0.4, np.random.default_rng(7)), expected)


def test_same_seed_same_images_and_frames_differ():
    image = np.full((20, 20, 3), 120, np.uint8)
    first = list(DegradedSource(frames(image), "dark", 3, seed=1))
    again = list(DegradedSource(frames(image), "dark", 3, seed=1))
    np.testing.assert_array_equal(first[1].image, again[1].image)
    assert not np.array_equal(first[0].image, first[1].image)
    assert first[1].timestamp == 0.1


def test_invalid_settings_raise():
    assert LIGHT_FACTORS[0] == 1.0
    with pytest.raises(ValueError, match="unknown degradation"):
        DegradedSource([], "fog", 1)
