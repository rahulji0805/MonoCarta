import numpy as np
import pytest

from monocarta.degrade import LIGHT_FACTORS, DegradedSource, darken
from monocarta.sources import Frame


def frames(image):
    return [Frame(0, 0.0, image), Frame(1, 0.1, image)]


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


def test_level_0_changes_nothing():
    image = np.arange(300, dtype=np.uint8).reshape(10, 10, 3)
    for frame in DegradedSource(frames(image), "dark", 0):
        np.testing.assert_array_equal(frame.image, image)


def test_darken_is_unchanged():
    """The published low light results were made with images that match these values."""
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
