"""Connects all parts: images go in, poses and a map come out."""

import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from monocarta.camera import Camera
from monocarta.diagnostics import TrackingReport
from monocarta.evaluate import Trajectory
from monocarta.features import FeatureExtractor, OrbExtractor
from monocarta.geometry import invert_pose
from monocarta.initializer import Initializer, InitializerConfig, TwoViewResult
from monocarta.loop import LoopCloser, LoopConfig
from monocarta.map import NO_POINT, KeyFrame, SlamMap, TrackedFrame
from monocarta.mapper import LocalMapper, MapperConfig, optimize_map
from monocarta.matching import CudaDescriptorMatcher, DescriptorMatcher, Matcher
from monocarta.sources import Frame
from monocarta.tracker import Tracker, TrackerConfig, needs_keyframe

logger = logging.getLogger(__name__)

# A map that fails within its first second was probably initialized wrongly.
_MIN_MAP_AGE = 30  # frames


class Status(Enum):
    """What the system knows about the current frame."""

    INITIALIZING = "INITIALIZING"
    TRACKING = "TRACKING"
    LOST = "LOST"


@dataclass(frozen=True)
class FrameResult:
    """Read-only outcome of one frame, for the viewer and for statistics."""

    status: Status
    frame: TrackedFrame
    is_keyframe: bool
    milliseconds: float
    report: TrackingReport = field(default_factory=TrackingReport)


@dataclass(frozen=True)
class _FrameRecord:
    """Pose of a frame relative to a keyframe, so later map corrections also move the frame."""

    index: int
    timestamp: float
    keyframe: KeyFrame | None  # None if the frame has no pose
    T_frame_keyframe: np.ndarray | None


class Slam:
    """The complete monocular SLAM system. Feed frames in order to `process`."""

    def __init__(
        self,
        camera: Camera,
        extractor: FeatureExtractor,
        matcher: Matcher,
        initializer_config: InitializerConfig | None = None,
        tracker_config: TrackerConfig | None = None,
        mapper_config: MapperConfig | None = None,
        loop_config: LoopConfig | None = None,
        keep_images: bool = False,
    ) -> None:
        self.camera = camera
        self.extractor = extractor
        self.matcher = matcher
        self.tracker_config = tracker_config or TrackerConfig()
        self.initializer = Initializer(camera, matcher, initializer_config or InitializerConfig())
        self.tracker = Tracker(camera, matcher, self.tracker_config)
        self.mapper = LocalMapper(camera, matcher, mapper_config or MapperConfig())
        self.loop_closer = LoopCloser(camera, matcher, loop_config or LoopConfig())
        self.mapper.on_keyframe_removed = self._reattach_frames
        self.keep_images = keep_images
        self.map = SlamMap()  # the one in use
        self.maps = [self.map]  # oldest first; the others wait until their place is seen again
        self.status = Status.INITIALIZING
        self.reference: KeyFrame | None = None
        self.reference_points = 0
        self.initialized_at = 0
        self.lost_since = 0  # frame index
        self.records: list[_FrameRecord] = []

    def process(self, frame: Frame) -> FrameResult:
        """Track one image and update the map if it becomes a keyframe."""
        start = time.perf_counter()
        height, width = frame.image.shape[:2]
        if (width, height) != (self.camera.width, self.camera.height):
            raise ValueError(
                f"image is {width}x{height}, but the calibration is for "
                f"{self.camera.width}x{self.camera.height}; calibrate with the same settings"
            )
        features = self.extractor.extract(frame.image)
        current = TrackedFrame(
            frame.index, frame.timestamp, features, np.full(len(features), NO_POINT)
        )
        image = frame.image if self.keep_images else None
        is_keyframe = False
        report = TrackingReport()
        if self.status is Status.INITIALIZING:
            is_keyframe = self._try_initialize(current, image)
        else:
            if self.status is Status.TRACKING:
                tracked = self.tracker.track(current, self.map, self.reference)
            else:
                tracked = self._relocalize(current)
            report = self.tracker.report
            if tracked:
                self.status = Status.TRACKING
                is_keyframe = self._maybe_add_keyframe(current, image)
            elif self.status is Status.TRACKING:
                report.map_discarded = self._handle_loss(current)
            else:
                is_keyframe = self._try_new_map(current, image)
                if is_keyframe:
                    report = TrackingReport()  # the failed search does not matter any more
        self._record(current)
        milliseconds = 1000 * (time.perf_counter() - start)
        return FrameResult(self.status, current, is_keyframe, milliseconds, report)

    def trajectory(self) -> Trajectory:
        """All frame poses, using the latest keyframe poses, plus the frames without a pose.

        Only frames of the map in use have a pose: another map has its own origin and scale.
        """
        times, poses, lost = [], [], []
        for record in self.records:
            keyframe = record.keyframe
            if not _belongs(record, self.map):
                lost.append(record.timestamp)
                continue
            relative = record.T_frame_keyframe.copy()
            relative[:3, 3] *= keyframe.scale
            times.append(record.timestamp)
            poses.append(relative @ keyframe.T_cw)
        poses_cw = np.array(poses).reshape(-1, 4, 4)
        return Trajectory(np.array(times), poses_cw, np.array(lost))

    def has_pose(self) -> list[bool]:
        """For every frame so far, whether the trajectory contains it."""
        return [_belongs(record, self.map) for record in self.records]

    def in_other_map(self) -> list[bool]:
        """For every frame so far, whether it has a pose only in a map that is not in use."""
        return [
            record.keyframe is not None and not _belongs(record, self.map)
            for record in self.records
        ]

    def finish(self) -> bool:
        """Call after the last frame: puts the map with most frames in use, for all results.

        Returns True if that is another map than the last one.
        """
        before = self.map
        counts = [sum(_belongs(r, m) for r in self.records) for m in self.maps]
        self.map = self.maps[int(np.argmax(counts))]
        posed = {r.index for r in self.records if _belongs(r, self.map)}
        self.loop_closer.closed = [c for c in self.loop_closer.closed if c[0] in posed]
        return self.map is not before

    def _try_initialize(self, current: TrackedFrame, image: np.ndarray | None) -> bool:
        result = self.initializer.process(current)
        if result is None:
            return False
        if self.map.keyframes:
            self.map = SlamMap()
            self.maps.append(self.map)
            self.loop_closer.restart()
        self._create_initial_map(self.initializer.reference, current, result, image)
        self.status = Status.TRACKING
        self.initialized_at = current.index
        logger.info("initialized at frame %d with %d points", current.index, self.map.num_points)
        return True

    def _create_initial_map(
        self,
        first: TrackedFrame,
        second: TrackedFrame,
        result: TwoViewResult,
        image: np.ndarray | None,
    ) -> None:
        first.T_cw, second.T_cw = np.eye(4), result.T_21
        keyframe1 = self.map.add_keyframe(first, None)
        keyframe2 = self.map.add_keyframe(second, image)
        ids = self.map.add_points(result.points, keyframe1, result.matches[:, 0])
        keyframe1.point_ids[result.matches[:, 0]] = ids
        keyframe2.point_ids[result.matches[:, 1]] = ids
        if self.mapper.config.enable_ba:
            optimize_map(self.camera, self.map, [keyframe1.id, keyframe2.id], [], 20)
        second.T_cw = keyframe2.T_cw.copy()
        second.point_ids = keyframe2.point_ids.copy()
        self.tracker.last_frame = second
        self.tracker.velocity = np.eye(4)
        self.tracker.last_dt = None
        self._set_reference(keyframe2)

    def _maybe_add_keyframe(self, current: TrackedFrame, image: np.ndarray | None) -> bool:
        due = needs_keyframe(
            current.index - self.reference.index,
            len(current.tracked),
            self.reference_points,
            self.tracker_config,
        )
        if not due:
            return False
        keyframe = self.map.add_keyframe(current, image)
        self.mapper.process(self.map, keyframe)
        if self.loop_closer.config.enabled:
            scale_before = keyframe.scale
            changed = self._try_to_join(keyframe)
            if changed or self.loop_closer.process(self.map, self.mapper, keyframe):
                self.tracker.velocity[:3, 3] *= keyframe.scale / scale_before
        # Mapping refined the pose and added points; tracking continues from the result.
        current.T_cw = keyframe.T_cw.copy()
        current.point_ids = keyframe.point_ids.copy()
        self._set_reference(keyframe)
        return True

    def _set_reference(self, keyframe: KeyFrame) -> None:
        self.reference = keyframe
        self.reference_points = len(keyframe.tracked)

    def _try_to_join(self, keyframe: KeyFrame) -> bool:
        """Join the map in use with an older or newer one that shows the same place."""
        if len(self.maps) == 1 or keyframe.index - self.initialized_at < _MIN_MAP_AGE:
            return False  # a young map may still turn out to be wrong
        joined = self.loop_closer.join_maps(self.maps, self.map, self.mapper, keyframe)
        if joined is None:
            return False
        kept, absorbed = joined
        self.maps = [m for m in self.maps if m is not absorbed]
        self._use_map(kept)
        return True

    def _use_map(self, slam_map: SlamMap) -> None:
        self.map = slam_map
        self.initialized_at = min(k.index for k in slam_map.keyframes.values())
        # New keyframes get higher IDs than all others, which counts as distance in time.
        self.loop_closer.restart(last_loop_id=max(slam_map.keyframes))

    def _relocalize(self, current: TrackedFrame) -> bool:
        found = self.tracker.relocalize(current, self.maps)
        if found is None:
            return False
        slam_map, keyframe = found
        if slam_map is not self.map or self.reference is None:
            logger.info("frame %d is in an earlier map again", current.index)
            self._use_map(slam_map)
            self._set_reference(keyframe)
        return True

    def _try_new_map(self, current: TrackedFrame, image: np.ndarray | None) -> bool:
        """Lost for long: the camera may be in a place that no map shows."""
        _forget_pose(current)
        lost_frames = current.index - self.lost_since
        if lost_frames < self.tracker_config.frames_before_new_map:
            return False
        if lost_frames == self.tracker_config.frames_before_new_map:
            self.initializer.restart(current)
            return False
        return self._try_initialize(current, image)

    def _handle_loss(self, current: TrackedFrame) -> bool:
        """Returns True if the map was so young that it is thrown away."""
        _forget_pose(current)
        if current.index - self.initialized_at >= _MIN_MAP_AGE:
            self.status = Status.LOST
            self.lost_since = current.index
            return False
        # The frames of the discarded map lose their poses too, because the next map will have
        # an unrelated scale and origin.
        logger.info("lost at frame %d with a new map; starting over", current.index)
        self.records = [
            _FrameRecord(r.index, r.timestamp, None, None) if _belongs(r, self.map) else r
            for r in self.records
        ]
        self.maps = [m for m in self.maps if m is not self.map] or [SlamMap()]
        self.map = self.maps[-1]
        self.initializer.restart(current)
        self.loop_closer.restart()
        self.reference = None
        self.status = Status.LOST if self.map.keyframes else Status.INITIALIZING
        return True

    def _record(self, current: TrackedFrame) -> None:
        if current.T_cw is None:
            self.records.append(_FrameRecord(current.index, current.timestamp, None, None))
            return
        relative = current.T_cw @ invert_pose(self.reference.T_cw)
        relative[:3, 3] /= self.reference.scale
        self.records.append(
            _FrameRecord(current.index, current.timestamp, self.reference, relative)
        )

    def _reattach_frames(self, slam_map: SlamMap, removed: KeyFrame) -> None:
        """Express frames attached to a removed keyframe relative to the nearest one left."""
        others = [k for k in slam_map.keyframes.values() if k.id != removed.id]
        target = min(others, key=lambda k: abs(k.index - removed.index))
        T_removed_target = removed.T_cw @ invert_pose(target.T_cw)
        for index, record in enumerate(self.records):
            if record.keyframe is not removed:
                continue
            to_removed = record.T_frame_keyframe.copy()
            to_removed[:3, 3] *= removed.scale
            relative = to_removed @ T_removed_target
            relative[:3, 3] /= target.scale
            self.records[index] = _FrameRecord(record.index, record.timestamp, target, relative)


def _belongs(record: _FrameRecord, slam_map: SlamMap) -> bool:
    keyframe = record.keyframe
    return keyframe is not None and slam_map.keyframes.get(keyframe.id) is keyframe


def _forget_pose(frame: TrackedFrame) -> None:
    frame.T_cw = None
    frame.point_ids = np.full(len(frame.features), NO_POINT)


def build_slam(config: dict[str, Any], keep_images: bool = False) -> Slam:
    """Create the system described by a config file. Missing sections use the defaults."""
    camera = Camera(**config["camera"])
    extractor, matcher = _build_frontend(camera, config.get("frontend", {}))
    seed = config.get("seed", 0)
    return Slam(
        camera,
        extractor,
        matcher,
        InitializerConfig(**{"seed": seed, **config.get("initializer", {})}),
        TrackerConfig(**{"seed": seed, **config.get("tracker", {})}),
        MapperConfig(**config.get("mapper", {})),
        LoopConfig(**{"seed": seed, **config.get("loop", {})}),
        keep_images=keep_images,
    )


def _build_frontend(camera: Camera, config: dict[str, Any]) -> tuple[FeatureExtractor, Matcher]:
    kind = config.get("type", "orb")
    if kind == "orb":
        matcher_config = dict(config.get("matcher", {}))
        use_cuda = matcher_config.pop("cuda", False)
        matcher_type = CudaDescriptorMatcher if use_cuda else DescriptorMatcher
        return OrbExtractor(camera, **config.get("extractor", {})), matcher_type(**matcher_config)
    if kind == "aliked_lightglue":
        # Imported here because PyTorch is an optional and slow import.
        from monocarta.learned import AlikedExtractor, LightGlueMatcher

        return (
            AlikedExtractor(camera, **config.get("extractor", {})),
            LightGlueMatcher(**config.get("matcher", {})),
        )
    if kind == "xfeat":
        from monocarta.xfeat import XFeatExtractor, XFeatMatcher

        return (
            XFeatExtractor(camera, **config.get("extractor", {})),
            XFeatMatcher(**config.get("matcher", {})),
        )
    raise ValueError(f"unknown frontend type: {kind!r}")
