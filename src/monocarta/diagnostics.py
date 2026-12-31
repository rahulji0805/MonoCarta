"""Explains what tracking did in each frame, and why the camera was lost. It only observes."""

from __future__ import annotations

import csv
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from monocarta.system import FrameResult

NO_ROWS = np.empty(0, int)


class LossReason(Enum):
    """Why a frame has no pose. Later entries mean that tracking came further."""

    FEW_KEYPOINTS = "too few keypoints in the image"
    FEW_MATCHES = "too few matches with the map"
    PNP_FAILED = "PnP found no pose"
    FEW_INLIERS = "too few matches fit the pose"
    FEW_NEARBY_POINTS = "pose found, but too few map points around it"


@dataclass
class TrackingReport:
    """The outcome of the last attempt that succeeded, or of the failed one that came furthest."""

    method: str = ""  # "prediction", "keyframe" or "relocalization"; empty if nothing worked
    matches: int = 0
    inliers: int = 0
    rejected: np.ndarray = field(default_factory=lambda: NO_ROWS)  # features whose match was wrong
    reason: LossReason | None = None  # None if the frame has a pose, or if there is no map yet
    relocalization_tried: bool = False
    relocalized_with: int | None = None  # keyframe ID
    map_discarded: bool = False  # lost so early that the new map was thrown away

    def fail(
        self, reason: LossReason, matches: int, inliers: int = 0, rejected: np.ndarray = NO_ROWS
    ) -> None:
        """Note a failed attempt, unless an earlier one came further."""
        if self.reason is None or (_progress(reason), inliers, matches) > (
            _progress(self.reason),
            self.inliers,
            self.matches,
        ):
            self.reason, self.matches = reason, matches
            self.inliers, self.rejected = inliers, rejected

    def succeed(self, method: str) -> None:
        """Forget failed attempts, because a later one worked."""
        self.method, self.reason = method, None

    @property
    def relocalization(self) -> str:
        """The relocalization result in words, empty if it was not needed."""
        if not self.relocalization_tried:
            return ""
        if self.relocalized_with is None:
            return "failed"
        return f"found keyframe {self.relocalized_with}"


def _progress(reason: LossReason) -> int:
    return list(LossReason).index(reason)


@dataclass
class FrameRow:
    """One line of frames.csv."""

    frame: int
    timestamp: float
    status: str  # as known when the frame was processed
    has_pose: bool  # in the final trajectory; a discarded map takes its poses along
    is_keyframe: bool
    keypoints: int
    matches: int
    inliers: int
    rejected: int
    method: str
    reason: str
    relocalization: str
    map_discarded: bool
    milliseconds: float
    in_other_map: bool = False  # it has a pose, but in a map that was not joined to the saved one


@dataclass(frozen=True)
class LostInterval:
    """Consecutive frames without a pose."""

    kind: str  # "no map yet", "lost", "map discarded" or "in another map"
    first: int  # frame index
    last: int
    seconds: float
    reason: str  # why the first frame of the interval failed
    recovery: str


class TrackingLog:
    """Collects one row per frame."""

    def __init__(self) -> None:
        self.rows: list[FrameRow] = []

    def add(self, result: FrameResult) -> None:
        """Copy the numbers of a processed frame."""
        report, frame = result.report, result.frame
        self.rows.append(
            FrameRow(
                frame.index,
                frame.timestamp,
                result.status.value,
                frame.T_cw is not None,
                result.is_keyframe,
                len(frame.features),
                report.matches,
                report.inliers,
                len(report.rejected),
                report.method,
                report.reason.value if report.reason else "",
                report.relocalization,
                report.map_discarded,
                round(result.milliseconds, 2),
            )
        )

    def finish(self, has_pose: Iterable[bool], in_other_map: Iterable[bool]) -> None:
        """Replace the poses known at the time by those of the final trajectory."""
        for row, known, other in zip(self.rows, has_pose, in_other_map, strict=True):
            row.has_pose, row.in_other_map = bool(known), bool(other)

    def write_csv(self, path: Path) -> None:
        """One line per frame, with a header."""
        with open(path, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, list(FrameRow.__dataclass_fields__))
            writer.writeheader()
            writer.writerows(vars(row) for row in self.rows)

    def lost_intervals(self) -> list[LostInterval]:
        """All stretches of frames without a pose, in order."""
        groups: list[tuple[str, list[int]]] = []
        for index, row in enumerate(self.rows):
            if row.has_pose:
                continue
            kind = self._kind(row)
            if groups and groups[-1][0] == kind and groups[-1][1][-1] == index - 1:
                groups[-1][1].append(index)
            else:
                groups.append((kind, [index]))
        return [self._interval(kind, rows) for kind, rows in groups]

    @staticmethod
    def _kind(row: FrameRow) -> str:
        if row.in_other_map:
            return "in another map"
        if row.status == "TRACKING" or row.map_discarded:
            return "map discarded"
        return "lost" if row.status == "LOST" else "no map yet"

    def _interval(self, kind: str, indices: list[int]) -> LostInterval:
        first, last = self.rows[indices[0]], self.rows[indices[-1]]
        after = self.rows[indices[-1] + 1] if indices[-1] + 1 < len(self.rows) else None
        reason = first.reason
        recovery = ""
        if kind == "lost":
            recovery = "not recovered"
            if after is not None:
                recovery = f"new map from frame {after.frame}"
                if after.relocalization:
                    recovery = f"recovered at frame {after.frame} ({after.relocalization})"
        elif kind == "map discarded":
            reason = next((self.rows[i].reason for i in indices if self.rows[i].reason), "")
        end = after.timestamp if after is not None else last.timestamp
        return LostInterval(kind, first.frame, last.frame, end - first.timestamp, reason, recovery)

    def summary(self) -> list[str]:
        """Lines for the terminal: how many frames have no pose, and why."""
        intervals = self.lost_intervals()
        if not intervals:
            return ["without a pose   none"]
        lines = [
            f"without a pose   {sum(i.last - i.first + 1 for i in intervals)} frames in "
            f"{len(intervals)} intervals"
        ]
        for i in intervals:
            details = "; ".join(text for text in (i.reason, i.recovery) if text)
            lines.append(
                f"  frames {i.first:5d} to {i.last:5d}  {i.seconds:5.1f} s  {i.kind}"
                + (f": {details}" if details else "")
            )
        return lines
