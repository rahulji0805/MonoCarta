"""Measures how the time of a run is divided. Nothing is measured unless a timer is attached."""

import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from monocarta.system import Slam

Path = tuple[str, ...]


class StageTimer:
    """Adds up the time of nested stages. A stage is named by its path, outermost first."""

    def __init__(self) -> None:
        self.seconds: dict[Path, float] = {}
        self.calls: dict[Path, int] = {}
        self._active: Path = ()

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        """Time a block of code."""
        outer = self._active
        self._active = path = (*outer, name)
        # Reserve the place now, so that a stage is listed before the stages inside it.
        self.seconds.setdefault(path, 0.0)
        self.calls[path] = self.calls.get(path, 0) + 1
        start = time.perf_counter()
        try:
            yield
        finally:
            self.seconds[path] += time.perf_counter() - start
            self._active = outer

    def wrap(self, owner: object, method: str, name: str) -> None:
        """Replace a method of one object by a timed version."""
        original = getattr(owner, method)

        def timed(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
            with self.stage(name):
                return original(*args, **kwargs)

        setattr(owner, method, timed)

    def own_seconds(self, path: Path) -> float:
        """Time spent in a stage itself, without the stages inside it."""
        inside = (s for p, s in self.seconds.items() if p[:-1] == path)
        return self.seconds[path] - sum(inside)

    def by_name(self) -> dict[str, float]:
        """Own time of all stages with the same name, wherever they were called from."""
        totals: dict[str, float] = {}
        for path in self.seconds:
            totals[path[-1]] = totals.get(path[-1], 0.0) + self.own_seconds(path)
        return totals

    def report(self) -> dict[str, Any]:
        """Everything as plain values, for a JSON file."""
        return {
            " / ".join(path): {
                "seconds": round(seconds, 4),
                "own_seconds": round(self.own_seconds(path), 4),
                "calls": self.calls[path],
            }
            for path, seconds in self.seconds.items()
        }

    def table(self) -> str:
        """The stages as an indented text table. Shares are of the total time."""
        total = sum(s for p, s in self.seconds.items() if len(p) == 1) or 1.0
        lines = [f"{'stage':36} {'seconds':>9} {'share':>7} {'calls':>8} {'ms/call':>9}"]
        for path in sorted(self.seconds, key=self._order):
            seconds, calls = self.seconds[path], self.calls[path]
            name = "  " * (len(path) - 1) + path[-1]
            lines.append(
                f"{name:36} {seconds:9.2f} {100 * seconds / total:6.1f}% {calls:8d} "
                f"{1000 * seconds / calls:9.2f}"
            )
        return "\n".join(lines)

    def _order(self, path: Path) -> list[int]:
        """Children follow their parent, in the order in which they first ran."""
        rows = list(self.seconds)
        return [rows.index(path[: i + 1]) for i in range(len(path))]


def attach_timer(slam: Slam) -> StageTimer:
    """Time all stages of a system from now on. The results of the run do not change."""
    timer = StageTimer()
    timer.wrap(slam, "process", "frame")
    timer.wrap(slam.extractor, "extract", "feature extraction")
    for method in ("match", "match_projected", "similarity_votes"):
        timer.wrap(slam.matcher, method, "matching")
    timer.wrap(slam.initializer, "process", "initialization")
    timer.wrap(slam.tracker, "track", "tracking")
    timer.wrap(slam.tracker, "relocalize", "relocalization")
    timer.wrap(slam.mapper, "process", "mapping")
    timer.wrap(slam.mapper, "_triangulate_with", "triangulation")
    timer.wrap(slam.mapper, "fuse", "fusion")
    timer.wrap(slam.mapper, "local_bundle_adjustment", "bundle adjustment")
    timer.wrap(slam.loop_closer, "process", "loop closure")

    handle_loss = slam._handle_loss

    def handle_loss_and_reattach(*args: Any) -> None:  # noqa: ANN401
        before = slam.loop_closer
        handle_loss(*args)
        if slam.loop_closer is not before:  # a discarded map gets a new loop closer
            timer.wrap(slam.loop_closer, "process", "loop closure")

    slam._handle_loss = handle_loss_and_reattach
    return timer
