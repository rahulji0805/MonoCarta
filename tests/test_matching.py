import numpy as np
import pytest

from monocarta.features import Features, select_evenly
from monocarta.matching import DescriptorMatcher, paired_distances, pairwise_distances


def features(descriptors, keypoints=None, sizes=None) -> Features:
    count = len(descriptors)
    keypoints = np.zeros((count, 2)) if keypoints is None else np.asarray(keypoints, float)
    sizes = np.ones(count) if sizes is None else np.asarray(sizes, float)
    colors = np.zeros((count, 3), np.uint8)
    return Features(keypoints, keypoints, descriptors, sizes, colors, has_scale=True)


def random_descriptors(count: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (count, 32), dtype=np.uint8)


def test_hamming_distances_match_bit_counting():
    a, b = random_descriptors(20), random_descriptors(30, seed=1)
    expected = np.unpackbits(a[:, None] ^ b[None], axis=2).sum(axis=2)
    np.testing.assert_array_equal(pairwise_distances(a, b), expected)
    np.testing.assert_array_equal(paired_distances(a, b[:20]), np.diag(expected))


def test_float_distances():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(5, 8)).astype(np.float32)
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    expected = np.linalg.norm(a[:, None] - a[None], axis=2)
    np.testing.assert_allclose(pairwise_distances(a, a), expected, atol=1e-3)


def test_match_finds_a_permutation():
    descriptors = random_descriptors(100)
    order = np.random.default_rng(1).permutation(100)
    matches = DescriptorMatcher().match(features(descriptors), features(descriptors[order]))
    assert len(matches) == 100
    np.testing.assert_array_equal(order[matches[:, 1]], matches[:, 0])


def test_ratio_test_rejects_repeated_texture():
    one = random_descriptors(1)
    twins = np.vstack([one, one, random_descriptors(3, seed=2)])
    assert len(DescriptorMatcher().match(features(one), features(twins))) == 0


def test_allowed_mask_is_respected():
    descriptors = random_descriptors(10)
    allowed = np.ones((10, 10), bool)
    allowed[3] = False
    matches = DescriptorMatcher().match(features(descriptors), features(descriptors), allowed)
    assert sorted(matches[:, 0]) == [0, 1, 2, 4, 5, 6, 7, 8, 9]
    none = DescriptorMatcher().match(features(descriptors), features(descriptors), ~allowed & False)
    assert none.shape == (0, 2)


def test_match_projected_respects_radius_and_size():
    descriptors = random_descriptors(3)
    image = features(descriptors, [[10, 10], [50, 50], [90, 90]], sizes=[1, 1, 4])
    predicted = np.array([[12.0, 10.0], [70.0, 50.0], [90.0, 90.0]])
    matches = DescriptorMatcher().match_projected(descriptors, predicted, np.ones(3), 5.0, image)
    # Point 1 is 20 px away; point 2 is in place but four times too large.
    np.testing.assert_array_equal(matches, [[0, 0]])


@pytest.mark.parametrize("seed", range(5))
def test_match_projected_agrees_with_brute_force(seed):
    rng = np.random.default_rng(seed)
    points, image = random_descriptors(80, seed), random_descriptors(90, seed + 1)
    image[:60] = points[:60]
    keypoints = rng.uniform(0, 100, (90, 2))
    predicted = np.vstack(
        [keypoints[:60] + rng.normal(0, 3, (60, 2)), rng.uniform(0, 100, (20, 2))]
    )
    matcher = DescriptorMatcher(max_distance=110, ratio=0.95)
    matches = matcher.match_projected(
        points, predicted, np.ones(80), 15.0, features(image, keypoints)
    )

    best_of_feature = {}
    for p in range(80):
        near = np.flatnonzero(np.linalg.norm(keypoints - predicted[p], axis=1) <= 15.0)
        ranked = sorted((int(np.unpackbits(points[p] ^ image[f]).sum()), f) for f in near)
        if not ranked or ranked[0][0] > 110:
            continue
        if len(ranked) > 1 and ranked[0][0] >= 0.95 * ranked[1][0]:
            continue
        distance, f = ranked[0]
        if f not in best_of_feature or distance < best_of_feature[f][0]:
            best_of_feature[f] = (distance, p)
    expected = {(p, f) for f, (_, p) in best_of_feature.items()}
    assert {tuple(m) for m in matches} == expected
    assert len(expected) > 40


def test_empty_inputs():
    matcher, empty = DescriptorMatcher(), features(random_descriptors(0))
    full = features(random_descriptors(5))
    assert matcher.match(empty, full).shape == (0, 2)
    assert matcher.match(full, empty).shape == (0, 2)
    assert matcher.match_projected(
        full.descriptors, np.zeros((5, 2)), np.ones(5), 3.0, empty
    ).shape == (0, 2)


def test_select_evenly_takes_one_per_cell_before_seconds():
    positions = np.array([[1, 1], [2, 2], [3, 3], [40, 1], [1, 40]], float)
    responses = np.array([5.0, 9.0, 7.0, 1.0, 2.0])
    assert set(select_evenly(positions, responses, 32, 3)) == {1, 3, 4}
    assert list(select_evenly(positions, responses, 32, 4))[-1] == 2
