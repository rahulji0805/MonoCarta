"""Run every experiment and regenerate docs/results.md with its tables and plots.

    uv run --extra learned python scripts/benchmark.py              # run what is missing, report
    uv run --extra learned python scripts/benchmark.py --only accuracy
    uv run --extra learned python scripts/benchmark.py --check-timing FOLDER
    uv run --extra learned python scripts/benchmark.py --only timing
    uv run --extra learned python scripts/benchmark.py --report-only

Each run is stored as one JSON file in runs/benchmark, so an interrupted benchmark resumes.
Delete that folder after changing the algorithm. Accuracy runs execute in parallel; speed is
measured in separate runs, one at a time. For these, use AC power and leave the machine alone.
--check-timing repeats one stored speed run, to show whether new times can be compared with old
ones.
"""

import argparse
import json
import multiprocessing
import os
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np

from report import DEFAULT_FEATURES, write_report

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "runs" / "benchmark"
SEQUENCES = {
    "fr1_xyz": ("tum_fr1_xyz", "rgbd_dataset_freiburg1_xyz"),
    "fr1_desk": ("tum_fr1_desk", "rgbd_dataset_freiburg1_desk"),
    "fr2_xyz": ("tum_fr2_xyz", "rgbd_dataset_freiburg2_xyz"),
    "fr2_desk": ("tum_fr2_desk", "rgbd_dataset_freiburg2_desk"),
    "fr3_office": (
        "tum_fr3_long_office_household",
        "rgbd_dataset_freiburg3_long_office_household",
    ),
}
STUDY_SEQUENCES = ("fr1_xyz", "fr1_desk")  # short enough for 5 runs of every condition
FRONTENDS = ("orb", "aliked_lightglue")
SEEDS = range(5)
EQUAL_BUDGET = 1024  # ORB is also run with the default budget of ALIKED
TIMING_TOLERANCE = 0.10  # a larger change means that old and new times must not be mixed


@dataclass(frozen=True)
class Run:
    """One experiment. The fields fully determine the result.

    `num_features` is the most keypoints per image; None selects the default of the frontend.
    """

    sequence: str
    frontend: str = "orb"
    variant: str = "full"  # "no_ba", "no_loop" or "full"
    effect: str = "clean"  # "clean", "dark" or "blur"
    level: int = 0
    seed: int = 0
    timing: bool = False
    cuda: bool = False
    num_features: int | None = None

    def __post_init__(self) -> None:
        if self.num_features is None:
            object.__setattr__(self, "num_features", DEFAULT_FEATURES[self.frontend])

    @property
    def path(self) -> Path:
        """Where the result is stored."""
        parts = [self.sequence, self.frontend, self.variant, self.effect, self.level, self.seed]
        parts += ["timing"] if self.timing else []
        parts += ["cuda"] if self.cuda else []
        if self.num_features != DEFAULT_FEATURES[self.frontend]:
            parts.append(f"n{self.num_features}")
        return RESULTS / ("-".join(map(str, parts)) + ".json")


def plan_runs(sequences: list[str]) -> list[Run]:
    """All experiments for the sequences that are present."""
    runs = []
    for sequence in sequences:
        for seed in SEEDS:
            runs += [Run(sequence, variant=v, seed=seed) for v in ("no_ba", "no_loop", "full")]
            runs.append(Run(sequence, "aliked_lightglue", seed=seed))
            runs.append(Run(sequence, seed=seed, num_features=EQUAL_BUDGET))
        runs += [Run(sequence, frontend, timing=True) for frontend in FRONTENDS]
        runs.append(Run(sequence, timing=True, cuda=True))
        runs.append(Run(sequence, timing=True, num_features=EQUAL_BUDGET))
    for sequence in [s for s in STUDY_SEQUENCES if s in sequences]:
        for frontend in FRONTENDS:
            for effect in ("dark", "blur"):
                for level in range(1, 5):
                    runs += [
                        Run(sequence, frontend, effect=effect, level=level, seed=seed)
                        for seed in SEEDS
                    ]
    return runs


def run_config(run: Run) -> dict[str, Any]:
    """The SLAM settings of one experiment."""
    from monocarta.config import load_config

    config_name, folder = SEQUENCES[run.sequence]
    config = load_config(REPO / "configs" / f"{config_name}.yaml")
    config["source"]["path"] = str(REPO / "data" / folder)
    config["seed"] = run.seed
    config["frontend"] = {"type": run.frontend, "extractor": {"num_features": run.num_features}}
    if run.cuda:
        config["frontend"]["matcher"] = {"cuda": True}
    config["mapper"] = {"enable_ba": run.variant != "no_ba"}
    config["loop"] = {"enabled": run.variant == "full"}
    return config


def power_conditions(system: Path = Path("/sys")) -> dict[str, Any]:
    """Settings that change the speed of the computer. Unknown values are None (Linux only)."""

    def read(path: Path) -> str | None:
        try:
            return path.read_text().strip()
        except OSError:
            return None

    cpu = system / "devices/system/cpu"
    governors = {read(p) for p in cpu.glob("cpu[0-9]*/cpufreq/scaling_governor")} - {None}
    preferences = {read(p) for p in cpu.glob("cpu[0-9]*/cpufreq/energy_performance_preference")} - {
        None
    }
    supplies = (system / "class/power_supply").glob("*")
    mains = [read(p / "online") for p in supplies if read(p / "type") == "Mains"]
    return {
        "power_mode": read(system / "firmware/acpi/platform_profile"),
        "cpu_governor": ", ".join(sorted(governors)) or None,
        "cpu_energy_preference": ", ".join(sorted(preferences)) or None,
        "on_ac_power": "1" in mains if mains else None,
    }


def process_all(slam: Any, source: Iterable) -> tuple[list[float], list[bool], list[int]]:  # noqa: ANN401
    """Feed all frames. Returns milliseconds, keyframe flag and keypoint count of every frame."""
    milliseconds, keyframe_flags, keypoints = [], [], []
    for frame in source:
        result = slam.process(frame)
        milliseconds.append(result.milliseconds)
        keyframe_flags.append(result.is_keyframe)
        keypoints.append(len(result.frame.features))
    return milliseconds, keyframe_flags, keypoints


def execute(run: Run, path: Path | None = None) -> None:
    """Run SLAM once, evaluate it, and store the numbers in `path` (default: run.path)."""
    path = path or run.path
    import cv2

    from monocarta.degrade import DegradedSource
    from monocarta.evaluate import evaluate_trajectory, read_tum_trajectory
    from monocarta.sources import make_source
    from monocarta.system import build_slam

    if not run.timing:
        cv2.setNumThreads(2)
    config = run_config(run)

    # Read first, so that a bad file fails before the long part.
    reference = read_tum_trajectory(Path(config["source"]["path"]) / "groundtruth.txt")
    source = make_source(config["source"])
    if run.effect != "clean":
        source = DegradedSource(source, run.effect, run.level, run.seed)
    slam = build_slam(config)
    conditions = power_conditions() if run.timing else {}
    milliseconds, keyframe_flags, keypoints = process_all(slam, source)
    if run.timing and power_conditions() != conditions:
        raise RuntimeError(f"the power settings changed during {run.path.stem}; run it again")

    total = len(milliseconds)
    trajectory = slam.trajectory()
    record = {
        **asdict(run),
        "frames": total,
        "tracked_percent": 100 * len(trajectory.timestamps) / total,
        "ate": None,
        "rpe_translation": None,
        "rpe_rotation_deg": None,
        "keyframes": len(slam.map.keyframes),
        "loops": len(slam.loop_closer.closed),
        "ms_mean": float(np.mean(milliseconds)),
        "ms_median": float(np.median(milliseconds)),
        "ms_plain": float(np.mean(np.array(milliseconds)[~np.array(keyframe_flags)])),
        "ba_ms": float(np.mean(slam.mapper.ba_times_ms)) if slam.mapper.ba_times_ms else None,
        "keypoints_mean": float(np.mean(keypoints)),
        **conditions,
    }
    # Without a map there is no trajectory to align; the run then counts as failed.
    if len(trajectory.timestamps) >= 30:
        result = evaluate_trajectory(reference, trajectory)
        record["ate"] = result.ate_rmse
        if result.rpe.pairs_used:
            record["rpe_translation"] = result.rpe.translation_rmse
            record["rpe_rotation_deg"] = result.rpe.rotation_rmse_deg
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(record, indent=1))
    partial.rename(path)  # so a killed run never leaves a broken file


def run_missing(runs: list[Run], workers: int) -> None:
    """Execute the runs that have no result yet."""
    missing = [run for run in runs if not run.path.exists()]
    print(f"{len(runs) - len(missing)} runs done, {len(missing)} to do", flush=True)
    # CUDA cannot be used in forked processes, hence "spawn".
    context = multiprocessing.get_context("spawn")
    for timing, count in ((False, workers), (True, 1)):
        batch = [run for run in missing if run.timing == timing]
        if not batch:
            continue
        if timing:
            require_ac_power()
        with context.Pool(count, maxtasksperchild=8) as pool:
            for number, _ in enumerate(pool.imap_unordered(execute, batch), start=1):
                print(f"{'timing' if timing else 'accuracy'} {number}/{len(batch)}", flush=True)


def require_ac_power() -> None:
    """Print the power settings, and stop if the computer is known to run on battery."""
    conditions = power_conditions()
    print("timing conditions:", conditions, flush=True)
    if conditions["on_ac_power"] is False:
        raise SystemExit("speed is not measured on battery: connect AC power and start again")


def check_timing(folder: Path, repeats: int = 3) -> None:
    """Repeat the stored ORB run on fr1_desk, and compare the median time with the stored one."""
    if folder.resolve() == RESULTS.resolve():
        raise SystemExit("choose another folder: the stored results must not be overwritten")
    run = Run("fr1_desk", timing=True)
    stored = json.loads(run.path.read_text())["ms_mean"]
    require_ac_power()
    times = []
    for number in range(1, repeats + 1):
        path = folder / f"{run.path.stem}-repeat{number}.json"
        # A new process every time, as in the benchmark.
        with multiprocessing.get_context("spawn").Pool(1) as pool:
            pool.apply(execute, (run, path))
        times.append(json.loads(path.read_text())["ms_mean"])
        print(f"repeat {number}/{repeats}: {times[-1]:.1f} ms per frame", flush=True)
    change = np.median(times) / stored - 1
    print(f"stored {stored:.1f} ms, median now {np.median(times):.1f} ms, change {change:+.1%}")
    if abs(change) > TIMING_TOLERANCE:
        print("Too different: repeat ALL timing runs in one session, do not mix old and new.")
    else:
        print("Close enough: new timing runs can be compared with the stored ones.")


def main() -> None:
    """Parse arguments, run experiments, write the report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--sequences", nargs="+", choices=SEQUENCES, default=list(SEQUENCES))
    parser.add_argument("--only", choices=("accuracy", "timing"), help="run only this kind")
    parser.add_argument("--check-timing", type=Path, metavar="FOLDER", help="see above")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.check_timing:
        check_timing(args.check_timing)
        return
    present = [s for s in args.sequences if (REPO / "data" / SEQUENCES[s][1]).is_dir()]
    for sequence in set(args.sequences) - set(present):
        print(f"skipping {sequence}: not downloaded")
    if not args.report_only:
        runs = plan_runs(present)
        if args.only:
            runs = [run for run in runs if run.timing == (args.only == "timing")]
        run_missing(runs, args.workers)
        if args.only:
            return  # the report needs both kinds
    write_report(RESULTS, REPO / "docs")


if __name__ == "__main__":
    main()
