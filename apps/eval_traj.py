"""Compare an estimated trajectory with ground truth. Both files use the TUM format."""

import argparse

from monocarta.evaluate import evaluate_trajectory, read_tum_trajectory


def main() -> None:
    """Parse arguments, evaluate, and print the report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", help="ground-truth trajectory")
    parser.add_argument("estimate", help="estimated trajectory")
    parser.add_argument(
        "--max-time-diff", type=float, default=0.02, help="matching tolerance in seconds"
    )
    parser.add_argument("--rpe-delta", type=float, default=1.0, help="RPE interval in seconds")
    args = parser.parse_args()

    result = evaluate_trajectory(
        read_tum_trajectory(args.reference),
        read_tum_trajectory(args.estimate),
        max_time_diff=args.max_time_diff,
        rpe_delta=args.rpe_delta,
    )
    rpe = result.rpe
    total = result.estimated_poses + result.lost_frames
    print(f"tracked frames    {result.estimated_poses}/{total} ({result.tracked_percent:.1f}%)")
    print(f"matched to ref    {result.matched_poses}/{result.estimated_poses}")
    print(f"Sim(3) scale      {result.scale:.6f}")
    print(f"ATE RMSE          {result.ate_rmse:.6f} m")
    print(f"RPE translation   {rpe.translation_rmse:.6f} m per {args.rpe_delta:g} s")
    print(f"RPE rotation      {rpe.rotation_rmse_deg:.6f} deg per {args.rpe_delta:g} s")
    print(f"RPE pairs         {rpe.pairs_used} used, {rpe.pairs_skipped_lost} skipped (LOST gap)")


if __name__ == "__main__":
    main()
