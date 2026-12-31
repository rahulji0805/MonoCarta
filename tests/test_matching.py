import numpy as np
import pytest

from monocarta.features import Features, select_evenly
from monocarta.matching import (
    CudaDescriptorMatcher,
    DescriptorMatcher,
    EpipolarGate,
    nearest_distances,
    paired_distances,
    pairwise_distances,
)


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


def random_gate(a: Features, b: Features, seed: int = 0) -> EpipolarGate:
    rng = np.random.default_rng(seed)
    angles = rng.uniform(0, np.pi, len(a))
    lines = np.column_stack([np.cos(angles), np.sin(angles), rng.uniform(-60, 0, len(a))])
    return EpipolarGate(
        lines=lines.astype(np.float32),
        points=b.keypoints.astype(np.float32),
        max_distances=np.full(len(b), 25, np.float32),
        is_free_a=rng.random(len(a)) < 0.8,
        is_free_b=rng.random(len(b)) < 0.8,
    )


def noisy_pair(count: int, seed: int) -> tuple[Features, Features]:
    """Two images whose first features correspond, with a few flipped bits and many ties."""
    rng = np.random.default_rng(seed)
    a = random_descriptors(count, seed)
    a[count // 2 :: 7] = a[0]  # repeated texture
    b = a[rng.permutation(count)] ^ (1 << rng.integers(0, 12, (count, 32))).astype(np.uint8)
    keypoints = rng.uniform(0, 100, (2, count, 2))
    return features(a, keypoints[0]), features(b, keypoints[1])


def test_gate_is_respected():
    a, b = noisy_pair(300, 0)
    gate = random_gate(a, b)
    matches = DescriptorMatcher(max_distance=150, ratio=0.95).match(a, b, gate)
    assert len(matches) > 20
    rows, cols = matches.T
    assert gate.allowed(rows, cols).all()
    assert gate.is_free_a[rows].all() and gate.is_free_b[cols].all()
    closed = EpipolarGate(**{**vars(gate), "is_free_a": np.zeros(300, bool)})
    assert DescriptorMatcher().match(a, b, closed).shape == (0, 2)


@pytest.mark.parametrize("count", [1, 2, 37, 1500])
@pytest.mark.parametrize("gated", [False, True])
def test_cuda_matcher_equals_cpu_matcher(count, gated):
    try:
        cuda = CudaDescriptorMatcher(max_distance=150, ratio=0.95)
    except (ImportError, RuntimeError) as error:
        pytest.skip(str(error))
    a, b = noisy_pair(count, seed=count)
    gate = random_gate(a, b) if gated else None
    cpu_matches = DescriptorMatcher(max_distance=150, ratio=0.95).match(a, b, gate)
    np.testing.assert_array_equal(cuda.match(a, b, gate), cpu_matches)
    assert count < 1500 or len(cpu_matches) > 100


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


@pytest.mark.parametrize("count", [1, 2, 700])
def test_nearest_distances_equal_the_minimum_of_all_distances(count):
    rng = np.random.default_rng(count)
    a = rng.integers(0, 256, (300, 32), np.uint8)
    b = rng.integers(0, 256, (count, 32), np.uint8)
    b[0] = a[7]  # distance 0
    b[-1] = ~a[8]  # the largest possible distance
    np.testing.assert_array_equal(nearest_distances(a, b), pairwise_distances(a, b).min(axis=1))
    unit = rng.normal(size=(50, 16)).astype(np.float32)
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    expected = pairwise_distances(unit[:20], unit[20:]).min(axis=1)
    np.testing.assert_array_equal(nearest_distances(unit[:20], unit[20:]), expected)


def test_match_projected_caches_kdtree():
    descriptors = random_descriptors(20, seed=2)
    rng = np.random.default_rng(2)
    keypoints = rng.uniform(0, 200, (20, 2))
    image = features(descriptors, keypoints)
    assert "kdtree" not in image.cache
    matcher = DescriptorMatcher()
    matcher.match_projected(descriptors, keypoints, np.ones(20), 5.0, image)
    first_tree = image.cache["kdtree"]
    matcher.match_projected(descriptors, keypoints, np.ones(20), 5.0, image)
    assert image.cache["kdtree"] is first_tree
