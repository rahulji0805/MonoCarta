import numpy as np

from monocarta.camera import Camera
from monocarta.features import Features
from monocarta.loop import LoopCloser, LoopConfig
from monocarta.map import KeyFrame, SlamMap
from monocarta.matching import DescriptorMatcher
from monocarta.tracker import _scale_velocity


def _make_kf(kf_id: int, desc: np.ndarray, global_vec: np.ndarray | None = None) -> KeyFrame:
    count = len(desc)
    kps = np.zeros((count, 2), dtype=np.float64)
    sizes = np.ones(count, dtype=np.float64)
    colors = np.zeros((count, 3), dtype=np.uint8)
    cache = {}
    if global_vec is not None:
        cache["global_descriptor"] = global_vec.astype(np.float32)
    features = Features(kps, kps, desc, sizes, colors, has_scale=False, cache=cache)
    return KeyFrame(
        index=kf_id,
        timestamp=float(kf_id),
        features=features,
        point_ids=np.arange(count, dtype=int),
        T_cw=np.eye(4),
        id=kf_id,
    )


def test_scale_velocity_preserves_constant_fps_and_scales_variable_dt():
    T = np.eye(4)
    T[:3, 3] = [0.2, 0.0, 0.0]
    np.testing.assert_array_equal(_scale_velocity(T, 0.033, 0.033), T)
    np.testing.assert_array_equal(_scale_velocity(T, 0.033, None), T)
    doubled = _scale_velocity(T, 0.066, 0.033)
    np.testing.assert_allclose(doubled[:3, 3], [0.4, 0.0, 0.0], atol=1e-9)
    clamped = _scale_velocity(T, 1.0, 0.033)
    np.testing.assert_allclose(clamped[:3, 3], [0.8, 0.0, 0.0], atol=1e-9)


def test_loop_closer_uses_global_descriptor_votes_when_present():
    camera = Camera(fx=500, fy=500, cx=320, cy=240, width=640, height=480)
    closer = LoopCloser(camera, DescriptorMatcher(), LoopConfig())
    rng = np.random.default_rng(0)
    d = rng.integers(0, 256, (10, 32), dtype=np.uint8)
    query = _make_kf(0, d, np.array([1.0, 0.0, 0.0]))
    match = _make_kf(1, d, np.array([0.9, 0.4358899, 0.0]))
    other = _make_kf(2, d, np.array([0.0, 1.0, 0.0]))
    votes = closer._votes(query, [match, other])
    np.testing.assert_allclose(votes, [0.9, 0.0], atol=1e-6)


def test_loop_closer_falls_back_to_local_descriptors_without_global_vec():
    camera = Camera(fx=500, fy=500, cx=320, cy=240, width=640, height=480)
    closer = LoopCloser(camera, DescriptorMatcher(), LoopConfig())
    rng = np.random.default_rng(1)
    d = rng.integers(0, 256, (10, 32), dtype=np.uint8)
    query = _make_kf(0, d, np.array([1.0, 0.0]))
    without = _make_kf(1, d, None)
    votes = closer._votes(query, [without])
    assert votes[0] == len(d)


def test_matching_caches_kdtree_in_features_cache():
    rng = np.random.default_rng(2)
    d = rng.integers(0, 256, (20, 32), dtype=np.uint8)
    kps = rng.uniform(0, 200, (20, 2))
    feat = Features(kps, kps, d, np.ones(20), np.zeros((20, 3), np.uint8), has_scale=True)
    assert "kdtree" not in feat.cache
    DescriptorMatcher().match_projected(d, kps, np.ones(20), 5.0, feat)
    first_tree = feat.cache["kdtree"]
    DescriptorMatcher().match_projected(d, kps, np.ones(20), 5.0, feat)
    assert feat.cache["kdtree"] is first_tree


def test_recognize_uses_consistent_metric_when_descriptors_are_mixed():
    camera = Camera(fx=500, fy=500, cx=320, cy=240, width=640, height=480)
    rng = np.random.default_rng(3)
    d = rng.integers(0, 256, (40, 32), dtype=np.uint8)
    unit = np.array([1.0, 0.0, 0.0])

    for old_has_global, nb_has_global in ((True, False), (False, True)):
        closer = LoopCloser(camera, DescriptorMatcher(), LoopConfig())
        tried: list[int] = []

        def _record(_map, _kf, _omap, candidate, log=tried):
            log.append(candidate.id)
            return None

        closer._verify = _record

        slam_map = SlamMap()
        nb = _make_kf(1, d, unit if nb_has_global else None)
        old = _make_kf(2, d, unit if old_has_global else None)
        query = _make_kf(3, d, unit)
        slam_map.keyframes = {1: nb, 2: old, 3: query}

        closer._recognize(slam_map, query, [1], slam_map, [old])
        assert tried == [2]
