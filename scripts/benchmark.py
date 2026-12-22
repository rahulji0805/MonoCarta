"""Run every experiment and regenerate docs/results.md with its tables and plots.

    uv run --extra learned python scripts/benchmark.py              # run what is missing, report
    uv run --extra learned python scripts/benchmark.py --report-only

Each run is stored as one JSON file in runs/benchmark, so an interrupted benchmark resumes.
Delete that folder after changing the algorithm. Accuracy runs execute in parallel; speed is
measured in separate runs, one at a time.
"""

import argparse
import json
import multiprocessing
import os
from dataclasses import asdict, dataclass
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np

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


@dataclass(frozen=True)
class Run:
    """One experiment. The fields fully determine the result."""

    sequence: str
    frontend: str = "orb"
    variant: str = "full"  # "no_ba", "no_loop" or "full"
    effect: str = "clean"  # "clean", "dark" or "blur"
    level: int = 0
    seed: int = 0
    timing: bool = False
    cuda: bool = False

    @property
    def path(self) -> Path:
        """Where the result is stored."""
        parts = [self.sequence, self.frontend, self.variant, self.effect, self.level, self.seed]
        parts += ["timing"] if self.timing else []
        parts += ["cuda"] if self.cuda else []
        return RESULTS / ("-".join(map(str, parts)) + ".json")


def plan_runs(sequences: list[str]) -> list[Run]:
    """All experiments for the sequences that are present."""
    runs = []
    for sequence in sequences:
        for seed in SEEDS:
            runs += [Run(sequence, variant=v, seed=seed) for v in ("no_ba", "no_loop", "full")]
            runs.append(Run(sequence, "aliked_lightglue", seed=seed))
        runs += [Run(sequence, frontend, timing=True) for frontend in FRONTENDS]
        runs.append(Run(sequence, timing=True, cuda=True))
    for sequence in [s for s in STUDY_SEQUENCES if s in sequences]:
        for frontend in FRONTENDS:
            for effect in ("dark", "blur"):
                for level in range(1, 5):
                    runs += [
                        Run(sequence, frontend, effect=effect, level=level, seed=seed)
                        for seed in SEEDS
                    ]
    return runs


def execute(run: Run) -> None:
    """Run SLAM once, evaluate it, and store the numbers."""
    import cv2

    from monocarta.config import load_config
    from monocarta.degrade import DegradedSource
    from monocarta.evaluate import evaluate_trajectory, read_tum_trajectory
    from monocarta.sources import make_source
    from monocarta.system import build_slam

    if not run.timing:
        cv2.setNumThreads(2)
    config_name, folder = SEQUENCES[run.sequence]
    config = load_config(REPO / "configs" / f"{config_name}.yaml")
    config["source"]["path"] = str(REPO / "data" / folder)
    config["seed"] = run.seed
    config["frontend"] = {"type": run.frontend}
    if run.cuda:
        config["frontend"]["matcher"] = {"cuda": True}
    config["mapper"] = {"enable_ba": run.variant != "no_ba"}
    config["loop"] = {"enabled": run.variant == "full"}

    # Read first, so that a bad file fails before the long part.
    reference = read_tum_trajectory(REPO / "data" / folder / "groundtruth.txt")
    source = make_source(config["source"])
    if run.effect != "clean":
        source = DegradedSource(source, run.effect, run.level, run.seed)
    slam = build_slam(config)
    milliseconds, keyframe_flags = [], []
    for frame in source:
        result = slam.process(frame)
        milliseconds.append(result.milliseconds)
        keyframe_flags.append(result.is_keyframe)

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
    }
    # Without a map there is no trajectory to align; the run then counts as failed.
    if len(trajectory.timestamps) >= 30:
        result = evaluate_trajectory(reference, trajectory)
        record["ate"] = result.ate_rmse
        if result.rpe.pairs_used:
            record["rpe_translation"] = result.rpe.translation_rmse
            record["rpe_rotation_deg"] = result.rpe.rotation_rmse_deg
    RESULTS.mkdir(parents=True, exist_ok=True)
    partial = run.path.with_suffix(".partial")
    partial.write_text(json.dumps(record, indent=1))
    partial.rename(run.path)  # so a killed run never leaves a broken file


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
        with context.Pool(count, maxtasksperchild=8) as pool:
            for number, _ in enumerate(pool.imap_unordered(execute, batch), start=1):
                print(f"{'timing' if timing else 'accuracy'} {number}/{len(batch)}", flush=True)


def main() -> None:
    """Parse arguments, run experiments, write the report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--sequences", nargs="+", choices=SEQUENCES, default=list(SEQUENCES))
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    present = [s for s in args.sequences if (REPO / "data" / SEQUENCES[s][1]).is_dir()]
    for sequence in set(args.sequences) - set(present):
        print(f"skipping {sequence}: not downloaded")
    if not args.report_only:
        run_missing(plan_runs(present), args.workers)

    from report import write_report

    write_report(RESULTS, REPO / "docs")


if __name__ == "__main__":
    main()
