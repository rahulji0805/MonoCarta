"""Descriptor matching: between two images, and from projected map points to an image."""

from typing import Protocol

import numpy as np
from scipy.spatial import cKDTree

from monocarta.features import Features

NO_MATCHES = np.empty((0, 2), dtype=np.int64)


class Matcher(Protocol):
    """Matches are index pairs (M, 2); no index appears twice in a column."""

    def match(self, a: Features, b: Features, allowed: np.ndarray | None = None) -> np.ndarray:
        """Match two images. `allowed` (len(a), len(b)) bool forbids geometrically bad pairs."""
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

    def match(self, a: Features, b: Features, allowed: np.ndarray | None = None) -> np.ndarray:
        """Match two images over all pairs that `allowed` permits."""
        if len(a) == 0 or len(b) < 2:
            return NO_MATCHES
        if allowed is None:
            return self._select_mutual(pairwise_distances(a.descriptors, b.descriptors))
        # Most features are ruled out entirely when only unmapped ones may match, so skip them.
        rows, cols = np.flatnonzero(allowed.any(axis=1)), np.flatnonzero(allowed.any(axis=0))
        if len(rows) == 0 or len(cols) < 2:
            return NO_MATCHES
        distances = pairwise_distances(a.descriptors[rows], b.descriptors[cols])
        distances = np.where(allowed[np.ix_(rows, cols)], distances, np.inf)
        matches = self._select_mutual(distances)
        return np.column_stack([rows[matches[:, 0]], cols[matches[:, 1]]])

    def _select_mutual(self, distances: np.ndarray) -> np.ndarray:
        rows = np.arange(len(distances))
        best = np.argmin(distances, axis=1)
        best_distance = distances[rows, best]
        is_mutual = np.argmin(distances, axis=0)[best] == rows
        without_best = distances.copy()
        without_best[rows, best] = np.inf
        second_distance = without_best.min(axis=1)
        keep = (
            is_mutual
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
        pairs = cKDTree(predicted_pixels).sparse_distance_matrix(
            cKDTree(features.keypoints), radius * largest, output_type="ndarray"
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
        votes = [
            np.count_nonzero(
                pairwise_distances(query.descriptors, other).min(axis=1) <= 0.7 * self.max_distance
            )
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


def paired_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance between a[i] and b[i], (N,) float32."""
    if a.dtype == np.uint8:
        return np.bitwise_count(a ^ b).sum(axis=1).astype(np.float32)
    return np.linalg.norm(a - b, axis=1)


def _bits_as_signs(descriptors: np.ndarray) -> np.ndarray:
    return np.unpackbits(descriptors, axis=1).astype(np.float32) * 2 - 1
