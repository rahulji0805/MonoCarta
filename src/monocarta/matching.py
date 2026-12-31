"""Descriptor matching: between two images, and from projected map points to an image."""

from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np
from scipy.spatial import cKDTree

from monocarta.features import Features

NO_MATCHES = np.empty((0, 2), dtype=np.int64)


@dataclass(frozen=True)
class EpipolarGate:
    """Which pairs of features (a, b) the known camera poses allow.

    Feature b must lie close to the line that feature a draws in image b, and both features
    must be marked as free. All arrays are float32 or bool, as the CUDA kernel expects.
    """

    lines: np.ndarray  # (len(a), 3) lines in image b, with a unit normal
    points: np.ndarray  # (len(b), 2) pixels
    max_distances: np.ndarray  # (len(b),) pixels
    is_free_a: np.ndarray  # (len(a),) bool
    is_free_b: np.ndarray  # (len(b),) bool

    def allowed(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """Evaluate the distance test for index arrays that broadcast against each other."""
        # The kernel evaluates the same float32 expression in the same order, so CPU and GPU
        # agree on every bit.
        lines, points = self.lines[rows], self.points[cols]
        distance = lines[..., 0] * points[..., 0] + lines[..., 1] * points[..., 1] + lines[..., 2]
        return np.abs(distance) < self.max_distances[cols]


class Matcher(Protocol):
    """Matches are index pairs (M, 2); no index appears twice in a column."""

    def match(self, a: Features, b: Features, gate: EpipolarGate | None = None) -> np.ndarray:
        """Match two images, using only pairs that the gate allows."""
        ...

    def match_projected(
        self,
        descriptors: np.ndarray,
        predicted_pixels: np.ndarray,
        predicted_sizes: np.ndarray,
        radius: float,
        features: Features,
    ) -> np.ndarray:
        """Match P map points to the features near their predicted pixel (P, 2)."""
        ...

    def similarity_votes(self, query: Features, others: list[np.ndarray]) -> np.ndarray:
        """How many query descriptors have a close match in each descriptor set, (len(others),)."""
        ...


class DescriptorMatcher:
    """Nearest-neighbour matching with a ratio test and a mutual check.

    Works for binary descriptors (Hamming distance) and for unit-length float descriptors
    (Euclidean distance). `max_distance` is in the unit of the metric.
    """

    def __init__(self, max_distance: float = 64, ratio: float = 0.8) -> None:
        self.max_distance = max_distance
        self.ratio = ratio

    def match(self, a: Features, b: Features, gate: EpipolarGate | None = None) -> np.ndarray:
        """Match two images over all pairs that the gate allows."""
        if gate is None:
            rows, cols = np.arange(len(a)), np.arange(len(b))
        else:
            rows, cols = np.flatnonzero(gate.is_free_a), np.flatnonzero(gate.is_free_b)
        if len(rows) == 0 or len(cols) == 0:
            return NO_MATCHES
        distances = pairwise_distances(a.descriptors[rows], b.descriptors[cols])
        if gate is not None:
            distances[~gate.allowed(rows[:, None], cols[None, :])] = np.inf
        matches = self._select_mutual(distances)
        return np.column_stack([rows[matches[:, 0]], cols[matches[:, 1]]])

    def _select_mutual(self, distances: np.ndarray) -> np.ndarray:
        rows = np.arange(len(distances))
        best = np.argmin(distances, axis=1)
        best_distance = distances[rows, best].copy()
        best_of_column = np.argmin(distances, axis=0)
        distances[rows, best] = np.inf  # what remains is the runner-up
        second_distance = distances.min(axis=1)
        return self._accept(best, best_distance, second_distance, best_of_column)

    def _accept(
        self,
        best: np.ndarray,
        best_distance: np.ndarray,
        second_distance: np.ndarray,
        best_of_column: np.ndarray,
    ) -> np.ndarray:
        """Apply the mutual check, the distance limit and the ratio test."""
        rows = np.arange(len(best))
        keep = (
            (best_of_column[best] == rows)
            & (best_distance <= self.max_distance)
            & (best_distance < self.ratio * second_distance)
        )
        return np.column_stack([rows[keep], best[keep]])

    def match_projected(
        self,
        descriptors: np.ndarray,
        predicted_pixels: np.ndarray,
        predicted_sizes: np.ndarray,
        radius: float,
        features: Features,
    ) -> np.ndarray:
        """Compare each point only with features close to its prediction, and of similar size."""
        if len(descriptors) == 0 or len(features) == 0:
            return NO_MATCHES
        # Coarse keypoints are located less precisely, so they get a larger search radius.
        # Dividing by the largest size once lets the tree use a single radius.
        largest = float(predicted_sizes.max())
        keypoint_tree = features.cache.get("kdtree")
        if keypoint_tree is None:
            keypoint_tree = cKDTree(features.keypoints)
            features.cache["kdtree"] = keypoint_tree
        pairs = cKDTree(predicted_pixels).sparse_distance_matrix(
            keypoint_tree, radius * largest, output_type="ndarray"
        )
        points, candidates = pairs["i"], pairs["j"]
        keep = pairs["v"] <= radius * predicted_sizes[points]
        if features.has_scale:
            size_ratio = features.sizes[candidates] / predicted_sizes[points]
            keep &= (size_ratio > 1 / 1.5) & (size_ratio < 1.5)
        points, candidates = points[keep], candidates[keep]
        distances = paired_distances(descriptors[points], features.descriptors[candidates])
        return self._select_from_pairs(points, candidates, distances)

    def _select_from_pairs(
        self, points: np.ndarray, candidates: np.ndarray, distances: np.ndarray
    ) -> np.ndarray:
        """Ratio test per point, then keep the best point for each feature."""
        order = np.lexsort((distances, points))
        points, candidates, distances = points[order], candidates[order], distances[order]
        is_best = np.r_[True, points[1:] != points[:-1]][: len(points)]
        # After sorting, the runner-up of a point directly follows its best candidate.
        has_second = np.r_[~is_best[1:], False][: len(points)]
        second = np.where(has_second, np.r_[distances[1:], np.inf][: len(points)], np.inf)
        keep = is_best & (distances <= self.max_distance) & (distances < self.ratio * second)
        points, candidates, distances = points[keep], candidates[keep], distances[keep]

        by_feature = np.lexsort((distances, candidates))
        _, first = np.unique(candidates[by_feature], return_index=True)
        winners = by_feature[first]
        return np.column_stack([points[winners], candidates[winners]])

    def similarity_votes(self, query: Features, others: list[np.ndarray]) -> np.ndarray:
        """Count query descriptors whose nearest neighbour passes the distance threshold."""
        if len(query) == 0 or not others:
            return np.zeros(len(others), dtype=int)
        # Comparing everything is affordable for a few hundred keyframes. It needs no
        # trained vocabulary and works for every descriptor type.
        limit = 0.7 * self.max_distance
        votes = [
            np.count_nonzero(nearest_distances(query.descriptors, other) <= limit)
            if len(other)
            else 0
            for other in others
        ]
        return np.array(votes)


def pairwise_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """All distances between two descriptor sets, (len(a), len(b)) float32."""
    if a.dtype == np.uint8:
        # With bits written as +1 and -1, equal bits add 1 to the dot product and different
        # bits subtract 1. So dot = bits - 2 * hamming, and BLAS does the heavy work.
        signs_a, signs_b = _bits_as_signs(a), _bits_as_signs(b)
        return (signs_a.shape[1] - signs_a @ signs_b.T) / 2
    # For unit vectors |a - b|^2 = 2 - 2 a.b
    return np.sqrt(np.maximum(2.0 - 2.0 * (a @ b.T), 0.0))


def nearest_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance from each descriptor of a to the closest one of b, (len(a),)."""
    if a.dtype == np.uint8:
        # Whole numbers, so this equals the minimum of pairwise_distances exactly. OpenCV counts
        # the bits directly, which is much faster when only the nearest one is needed.
        return cv2.batchDistance(a, b, cv2.CV_32S, normType=cv2.NORM_HAMMING, K=1)[0].ravel()
    return pairwise_distances(a, b).min(axis=1)


def paired_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance between a[i] and b[i], (N,) float32."""
    if a.dtype == np.uint8:
        return np.bitwise_count(a ^ b).sum(axis=1).astype(np.float32)
    return np.linalg.norm(a - b, axis=1)


def _bits_as_signs(descriptors: np.ndarray) -> np.ndarray:
    return np.unpackbits(descriptors, axis=1).astype(np.float32) * 2 - 1


class CudaDescriptorMatcher(DescriptorMatcher):
    """Same results as DescriptorMatcher for binary descriptors, with `match` on the GPU."""

    def __init__(self, max_distance: float = 64, ratio: float = 0.8) -> None:
        super().__init__(max_distance, ratio)
        try:
            from monocarta._cuda_matcher import HammingMatcher
        except ImportError as error:
            raise ImportError("the CUDA extension is not built; see cpp/README.md") from error
        self.kernel = HammingMatcher()

    def match(self, a: Features, b: Features, gate: EpipolarGate | None = None) -> np.ndarray:
        """Match two images over all pairs that the gate allows."""
        if len(a) == 0 or len(b) == 0:
            return NO_MATCHES
        geometry = (
            ()
            if gate is None
            else (gate.lines, gate.points, gate.max_distances, gate.is_free_a, gate.is_free_b)
        )
        best, best_distance, second_distance, best_of_column = self.kernel.match(
            a.descriptors, b.descriptors, *geometry
        )
        # Best index -1 means that no pair was allowed; its distance is infinite, so the
        # distance limit removes it.
        return self._accept(best, best_distance, second_distance, best_of_column)
