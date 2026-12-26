import csv

import numpy as np
import pytest

from monocarta.diagnostics import LossReason, TrackingLog, TrackingReport
from monocarta.matching import NO_MATCHES, DescriptorMatcher
from monocarta.sources import Frame
from monocarta.system import Slam, Status
from synthetic import CAMERA, SyntheticExtractor, image_of, make_scene


class BrokenMatcher(DescriptorMatcher):
    """Works normally until it is told to fail in a certain way."""

    failure = None

    def spoil(self, matches):
        if self.failure == "few":
            return NO_MATCHES
        if self.failure == "wrong":  # every match points to some other feature
            return np.column_stack([matches[:, 0], np.roll(matches[:, 1], len(matches) // 2)])
        return matches

    def match(self, a, b, gate=None):
        return self.spoil(super().match(a, b, gate))

    def match_projected(self, descriptors, pixels, sizes, radius, features):
        found = super().match_projected(descriptors, pixels, sizes, radius, features)
        return self.spoil(found)


def run(frames=150, failure=None, bad=range(0), blank=range(0), num_points=600):
    scene = make_scene(num_points=num_points, num_frames=frames, noise_px=0.5)
    matcher = BrokenMatcher()
    slam, log, results = Slam(CAMERA, SyntheticExtractor(scene, blank), matcher), TrackingLog(), []
    for m, t in enumerate(scene.trajectory.timestamps):
        matcher.failure = failure if m in bad else None
        results.append(slam.process(Frame(m, t, image_of(m))))
        log.add(results[-1])
    log.finish(slam.has_pose(), slam.in_other_map())
    return slam, log, results


def test_every_lost_frame_has_a_reason_and_recovery_is_reported():
    slam, log, results = run(blank=range(100, 110))
    for result in results:
        assert (result.status is Status.LOST) == (result.report.reason is not None)
    assert {results[m].report.reason for m in range(100, 110)} == {LossReason.FEW_KEYPOINTS}
    # Frame 100 loses the camera; relocalization starts with the next frame.
    assert not results[100].report.relocalization_tried
    assert results[101].report.relocalization == "failed"
    assert results[110].report.relocalized_with in slam.map.keyframes
    assert results[110].report.method == "relocalization"
    start, lost = log.lost_intervals()
    assert start.kind == "no map yet" and start.first == 0
    assert (lost.kind, lost.first, lost.last) == ("lost", 100, 109)
    assert lost.reason == LossReason.FEW_KEYPOINTS.value
    assert lost.recovery.startswith("recovered at frame 110 (found keyframe")
    assert lost.seconds == pytest.approx(10 / 30)


@pytest.mark.parametrize(
    "failure, reasons",
    [
        ("few", {LossReason.FEW_MATCHES}),
        ("wrong", {LossReason.PNP_FAILED, LossReason.FEW_INLIERS}),
    ],
)
def test_the_reason_names_the_step_that_failed(failure, reasons):
    results = run(failure=failure, bad=range(100, 150))[2]
    assert {r.report.reason for r in results[100:]} <= reasons
    assert results[99].report.reason is None


def test_the_attempt_that_came_furthest_is_reported():
    report = TrackingReport()
    report.fail(LossReason.FEW_INLIERS, 80, 9, np.arange(71))
    report.fail(LossReason.FEW_MATCHES, 12)
    assert (report.reason, report.matches, report.inliers) == (LossReason.FEW_INLIERS, 80, 9)
    report.fail(LossReason.FEW_NEARBY_POINTS, 20)
    assert report.reason is LossReason.FEW_NEARBY_POINTS
    report.succeed("keyframe")
    assert report.reason is None


def test_inliers_and_rejected_matches_are_counted():
    scene = make_scene(num_points=600, num_frames=60, noise_px=0.5, outlier_ratio=0.0)
    slam = Slam(CAMERA, SyntheticExtractor(scene), DescriptorMatcher())
    for m, t in enumerate(scene.trajectory.timestamps):
        result = slam.process(Frame(m, t, image_of(m)))
        report = result.report
        if result.status is Status.TRACKING and report.method:
            assert report.inliers >= 25
            assert report.matches == report.inliers + len(report.rejected)
            if not result.is_keyframe:  # mapping adds more points to a keyframe
                assert report.inliers == len(result.frame.tracked)
                assert not np.isin(report.rejected, result.frame.tracked).any()


def test_a_discarded_map_is_reported():
    """Lost within the first second: the map is thrown away together with its poses."""
    first = next(r.frame.index for r in run(60)[2] if r.status is Status.TRACKING)
    slam, log, results = run(60, blank=range(first + 5, first + 8))
    assert results[first + 5].report.map_discarded
    assert results[first + 5].status is Status.INITIALIZING
    assert not any(row.has_pose for row in log.rows[: first + 6])
    discarded = [i for i in log.lost_intervals() if i.kind == "map discarded"]
    assert (discarded[0].first, discarded[0].last) == (first, first + 5)
    assert discarded[0].reason == LossReason.FEW_KEYPOINTS.value


def test_csv_has_one_line_per_frame(tmp_path):
    slam, log, _ = run(blank=range(140, 150))
    log.write_csv(tmp_path / "frames.csv")
    rows = list(csv.DictReader((tmp_path / "frames.csv").open()))
    assert [int(r["frame"]) for r in rows] == list(range(150))
    assert sum(r["has_pose"] == "True" for r in rows) == len(slam.trajectory().timestamps)
    assert rows[-1]["reason"] == LossReason.FEW_KEYPOINTS.value
    assert "not recovered" in log.summary()[-1]
    assert "frames   140 to   149" in log.summary()[-1]


def test_summary_without_losses():
    assert TrackingLog().summary() == ["without a pose   none"]
