"""Learned frontend. Skipped without PyTorch; downloads the weights on first use."""

import cv2
import numpy as np
import pytest

pytest.importorskip("lightglue")

from monocarta.camera import Camera
from monocarta.learned import AlikedExtractor, LightGlueMatcher
from monocarta.matching import EpipolarGate

CAMERA = Camera(fx=500, fy=500, cx=320, cy=240, width=640, height=480)
SHIFT = 12


@pytest.fixture(scope="module")
def shifted_pair():
    """Smooth random texture, and the same texture moved to the right."""
    noise = np.random.default_rng(0).integers(0, 256, (60, 90, 3), np.uint8)
    texture = cv2.resize(noise, (720, 480), interpolation=cv2.INTER_CUBIC)
    extractor = AlikedExtractor(CAMERA, num_features=512)
    first = extractor.extract(texture[:, SHIFT : SHIFT + 640].copy())
    second = extractor.extract(texture[:, :640].copy())
    return first, second


def test_descriptors_have_unit_length(shifted_pair):
    first, _ = shifted_pair
    assert 100 < len(first) <= 512
    np.testing.assert_allclose(np.linalg.norm(first.descriptors, axis=1), 1.0, atol=1e-4)
    assert not first.has_scale


def test_lightglue_finds_the_shift(shifted_pair):
    first, second = shifted_pair
    matches = LightGlueMatcher().match(first, second)
    motion = second.keypoints[matches[:, 1]] - first.keypoints[matches[:, 0]]
    assert len(matches) > 100
    np.testing.assert_allclose(np.median(motion, axis=0), [SHIFT, 0], atol=0.3)


def test_projected_matching_works_with_float_descriptors(shifted_pair):
    first, second = shifted_pair
    predicted = first.keypoints + [SHIFT + 2, 1]
    matches = LightGlueMatcher().match_projected(
        first.descriptors, predicted, np.ones(len(first)), 6.0, second
    )
    motion = second.keypoints[matches[:, 1]] - first.keypoints[matches[:, 0]]
    assert len(matches) > 100
    assert np.mean(np.linalg.norm(motion - [SHIFT, 0], axis=1) < 1) > 0.95


def test_gate_filters_lightglue_matches(shifted_pair):
    first, second = shifted_pair
    lines = np.column_stack([np.zeros(len(first)), np.ones(len(first)), -first.keypoints[:, 1]])
    gate = EpipolarGate(
        lines.astype(np.float32),
        second.keypoints.astype(np.float32),
        np.full(len(second), 2, np.float32),
        np.arange(len(first)) % 2 == 0,
        np.ones(len(second), bool),
    )
    matches = LightGlueMatcher().match(first, second, gate)
    assert len(matches) > 50
    assert np.all(matches[:, 0] % 2 == 0)
