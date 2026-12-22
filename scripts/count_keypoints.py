"""Count the keypoints that each frontend really extracts from the original sequences.

    uv run --extra learned python scripts/count_keypoints.py

The feature budget is only a maximum. New benchmark runs store their own count; this script
supplies it for older results, without running SLAM. Extraction does not depend on the seed, so
one pass per sequence is enough. The counts go to runs/keypoints.json, which the report reads.
"""

import json
import multiprocessing

import numpy as np

from benchmark import FRONTENDS, REPO, RESULTS, SEQUENCES, Run, run_config


def count(run: Run) -> dict:
    """Extract features from every frame of one sequence."""
    import cv2

    from monocarta.sources import make_source
    from monocarta.system import build_slam

    cv2.setNumThreads(2)
    config = run_config(run)
    extractor = build_slam(config).extractor
    counts = [len(extractor.extract(frame.image)) for frame in make_source(config["source"])]
    return {
        "sequence": run.sequence,
        "frontend": run.frontend,
        "num_features": run.num_features,
        "frames": len(counts),
        "keypoints_mean": float(np.mean(counts)),
        "keypoints_min": min(counts),
        "keypoints_max": max(counts),
        "frames_below_budget": sum(c < run.num_features for c in counts),
    }


def main() -> None:
    """Count all sequences that are present, and store the result."""
    present = [s for s, (_, folder) in SEQUENCES.items() if (REPO / "data" / folder).is_dir()]
    runs = [Run(sequence, frontend) for sequence in present for frontend in FRONTENDS]
    with multiprocessing.get_context("spawn").Pool(4) as pool:
        records = pool.map(count, runs, chunksize=1)
    for r in records:
        print(
            f"{r['sequence']:11} {r['frontend']:17} budget {r['num_features']}: "
            f"mean {r['keypoints_mean']:.1f}, min {r['keypoints_min']}, max {r['keypoints_max']}, "
            f"below budget in {r['frames_below_budget']} of {r['frames']} frames"
        )
    path = RESULTS.parent / "keypoints.json"
    path.write_text(json.dumps(records, indent=1))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
