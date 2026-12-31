"""The map: 3D points, keyframes, and which keyframe sees which point."""

from dataclasses import dataclass

import numpy as np

from monocarta.features import Features
from monocarta.geometry import Sim3, invert_pose, make_pose

NO_POINT = -1


@dataclass
class TrackedFrame:
    """An image after feature extraction. The pose is None until it has been estimated."""

    index: int
    timestamp: float
    features: Features
    point_ids: np.ndarray  # (N,) map point seen at each keypoint, or NO_POINT
    T_cw: np.ndarray | None = None

    @property
    def tracked(self) -> np.ndarray:
        """Indices of keypoints that see a map point."""
        return np.flatnonzero(self.point_ids != NO_POINT)


@dataclass
class KeyFrame(TrackedFrame):
    """A frame kept in the map."""

    id: int = -1
    image: np.ndarray | None = None  # BGR, kept for the display cloud only
    scale: float = 1.0  # accumulated by loop closures and joins; rescales attached frames

    @property
    def center_w(self) -> np.ndarray:
        """Camera centre in the world frame, (3,)."""
        return invert_pose(self.T_cw)[:3, 3]


class SlamMap:
    """Points live in parallel arrays, so per-frame code can be vectorized.

    A point's ID is its row. Rows are never reused or reordered, so IDs stay valid;
    removed points are only marked dead.
    """

    def __init__(self) -> None:
        self.keyframes: dict[int, KeyFrame] = {}
        self._next_keyframe_id = 0
        self.positions = np.empty((0, 3))
        self.descriptors: np.ndarray | None = None  # width and dtype depend on the extractor
        self.colors = np.empty((0, 3), np.uint8)
        self.normals = np.empty((0, 3))  # mean direction from the cameras to the point
        self.world_sizes = np.empty(0)  # keypoint size times distance: predicts image size
        self.alive = np.empty(0, bool)
        self.visible_count = np.empty(0, int)  # frames in which the point should be visible
        self.found_count = np.empty(0, int)  # frames in which it was matched
        self.created_by = np.empty(0, int)  # keyframe ID
        self.replaced_by = np.empty(0, int)  # NO_POINT unless merged into another point
        self._capacity = 0
        self._buffers: dict[str, np.ndarray] = {}

    @property
    def num_points(self) -> int:
        """Number of living points."""
        return int(np.count_nonzero(self.alive))

    def add_keyframe(self, frame: TrackedFrame, image: np.ndarray | None) -> KeyFrame:
        """Store a copy of a tracked frame as a keyframe."""
        keyframe = KeyFrame(
            frame.index,
            frame.timestamp,
            frame.features,
            frame.point_ids.copy(),
            frame.T_cw.copy(),
            id=self._next_keyframe_id,
            image=image,
        )
        self.keyframes[keyframe.id] = keyframe
        self._next_keyframe_id += 1
        return keyframe

    def add_points(
        self, positions: np.ndarray, keyframe: KeyFrame, feature_indices: np.ndarray
    ) -> np.ndarray:
        """Create points (P, 3) first described by the given keypoints. Returns their IDs."""
        count, first_id = len(positions), len(self.positions)
        ids = np.arange(first_id, first_id + count)
        features = keyframe.features
        descriptors = features.descriptors[feature_indices]
        if self.descriptors is None:
            self.descriptors = descriptors[:0]
        if count == 0:
            return ids
        directions = positions - keyframe.center_w
        distances = np.linalg.norm(directions, axis=1)
        needed = first_id + count
        buffers_match = bool(self._buffers) and all(
            getattr(self, name).base is buf for name, buf in self._buffers.items()
        )
        if needed > self._capacity or not buffers_match:
            new_capacity = max(needed, 2 * max(self._capacity, first_id), 1024)
            new_buffers = {
                "positions": np.empty((new_capacity, 3), dtype=self.positions.dtype),
                "descriptors": np.empty(
                    (new_capacity, *descriptors.shape[1:]), dtype=descriptors.dtype
                ),
                "colors": np.empty((new_capacity, 3), dtype=self.colors.dtype),
                "normals": np.empty((new_capacity, 3), dtype=self.normals.dtype),
                "world_sizes": np.empty(new_capacity, dtype=self.world_sizes.dtype),
                "alive": np.empty(new_capacity, dtype=self.alive.dtype),
                "visible_count": np.empty(new_capacity, dtype=self.visible_count.dtype),
                "found_count": np.empty(new_capacity, dtype=self.found_count.dtype),
                "created_by": np.empty(new_capacity, dtype=self.created_by.dtype),
                "replaced_by": np.empty(new_capacity, dtype=self.replaced_by.dtype),
            }
            if first_id:
                for name, buf in new_buffers.items():
                    buf[:first_id] = getattr(self, name)
            self._buffers = new_buffers
            self._capacity = new_capacity
        end = slice(first_id, needed)
        self._buffers["positions"][end] = positions
        self._buffers["descriptors"][end] = descriptors
        self._buffers["colors"][end] = features.colors[feature_indices]
        self._buffers["normals"][end] = directions / distances[:, None]
        self._buffers["world_sizes"][end] = features.sizes[feature_indices] * distances
        self._buffers["alive"][end] = True
        self._buffers["visible_count"][end] = 1
        self._buffers["found_count"][end] = 1
        self._buffers["created_by"][end] = keyframe.id
        self._buffers["replaced_by"][end] = NO_POINT
        for name, buf in self._buffers.items():
            setattr(self, name, buf[:needed])
        return ids

    def refresh_appearance(self, keyframe: KeyFrame) -> None:
        """Describe the points of a keyframe by how they look in it.

        The latest view is the best predictor of how the next frame will see the point.
        """
        seen = keyframe.tracked
        ids = keyframe.point_ids[seen]
        directions = self.positions[ids] - keyframe.center_w
        distances = np.linalg.norm(directions, axis=1)
        self.descriptors[ids] = keyframe.features.descriptors[seen]
        self.world_sizes[ids] = keyframe.features.sizes[seen] * distances
        self.normals[ids] = directions / distances[:, None]

    def remove_points(self, ids: np.ndarray) -> None:
        """Mark points dead and erase them from all keyframes."""
        self.alive[ids] = False
        self._relabel(self._identity_table(ids, NO_POINT))

    def merge_points(self, old_ids: np.ndarray, new_ids: np.ndarray) -> None:
        """Replace each old point with the new one. No ID may appear in both arrays."""
        self.alive[old_ids] = False
        self.replaced_by[old_ids] = new_ids
        self._relabel(self._identity_table(old_ids, new_ids))

    def remove_keyframe(self, keyframe_id: int) -> KeyFrame:
        """Take a keyframe out of the map. Its points stay."""
        return self.keyframes.pop(keyframe_id)

    def absorb(self, other: "SlamMap", S_self_other: Sim3) -> int:
        """Move everything from another map into this one, which keeps its own coordinates.

        Keyframe objects stay the same, but get new IDs, as do the points. The place where both
        maps overlap then has every point twice. Returns the number added to the point IDs.
        """
        scale, R, t = S_self_other
        point_offset, keyframe_offset = len(self.positions), self._next_keyframe_id
        for keyframe in other.keyframes.values():
            keyframe.id += keyframe_offset
            keyframe.point_ids[keyframe.tracked] += point_offset
            # x_cam and scale * x_cam project alike, so the pose stays rigid in the new units.
            R_cam_self = keyframe.T_cw[:3, :3] @ R.T
            keyframe.T_cw = make_pose(R_cam_self, scale * keyframe.T_cw[:3, 3] - R_cam_self @ t)
            keyframe.scale *= scale
            self.keyframes[keyframe.id] = keyframe
        self._next_keyframe_id += other._next_keyframe_id
        replaced_by = other.replaced_by.copy()
        replaced_by[replaced_by != NO_POINT] += point_offset
        self.positions = np.vstack([self.positions, scale * other.positions @ R.T + t])
        self.descriptors = np.vstack([self.descriptors, other.descriptors])
        self.colors = np.vstack([self.colors, other.colors])
        self.normals = np.vstack([self.normals, other.normals @ R.T])
        self.world_sizes = np.r_[self.world_sizes, scale * other.world_sizes]
        self.alive = np.r_[self.alive, other.alive]
        self.visible_count = np.r_[self.visible_count, other.visible_count]
        self.found_count = np.r_[self.found_count, other.found_count]
        self.created_by = np.r_[self.created_by, other.created_by + keyframe_offset]
        self.replaced_by = np.r_[self.replaced_by, replaced_by]
        self._capacity = 0
        self._buffers = {}
        return point_offset

    def resolve(self, ids: np.ndarray) -> np.ndarray:
        """Follow merges and turn dead points into NO_POINT. Used for IDs held by frames."""
        ids = ids.copy()
        while True:
            valid = ids != NO_POINT
            target = np.where(valid, self.replaced_by[ids], NO_POINT)
            if np.all(target == NO_POINT):
                break
            ids = np.where(target != NO_POINT, target, ids)
        ids[(ids != NO_POINT) & ~self.alive[ids]] = NO_POINT
        return ids

    def observation_counts(self) -> np.ndarray:
        """Number of keyframes that see each point, indexed by point ID."""
        counts = np.zeros(len(self.positions), int)
        for keyframe in self.keyframes.values():
            ids = keyframe.point_ids
            counts[ids[ids != NO_POINT]] += 1
        return counts

    def shared_points(self, ids: np.ndarray) -> dict[int, int]:
        """Keyframe ID -> how many of the given points it sees, most first, zeros left out."""
        is_wanted = np.zeros(len(self.positions) + 1, bool)  # the extra row serves NO_POINT = -1
        is_wanted[ids[ids != NO_POINT]] = True
        counts = {
            keyframe.id: int(np.count_nonzero(is_wanted[keyframe.point_ids]))
            for keyframe in self.keyframes.values()
        }
        ranked = sorted(counts.items(), key=lambda item: -item[1])
        return {keyframe_id: count for keyframe_id, count in ranked if count > 0}

    def points_seen_by(self, keyframe_ids: list[int]) -> np.ndarray:
        """Unique point IDs seen by any of the keyframes."""
        if not keyframe_ids:
            return np.empty(0, int)
        ids = np.unique(np.concatenate([self.keyframes[k].point_ids for k in keyframe_ids]))
        return ids[ids != NO_POINT]

    def _identity_table(self, ids: np.ndarray, targets: np.ndarray | int) -> np.ndarray:
        # The last row makes table[NO_POINT] == NO_POINT, because -1 indexes from the end.
        table = np.r_[np.arange(len(self.positions)), NO_POINT]
        table[ids] = targets
        return table

    def _relabel(self, table: np.ndarray) -> None:
        for keyframe in self.keyframes.values():
            ids = table[keyframe.point_ids]
            # After a merge one keyframe may see the same point twice; keep the first.
            _, first = np.unique(ids, return_index=True)
            keyframe.point_ids = np.full(len(ids), NO_POINT)
            keyframe.point_ids[first] = ids[first]
