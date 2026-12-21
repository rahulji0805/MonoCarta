# Monocarta

*One camera in, a 3D map out.*

Monocular visual SLAM in Python. Work in progress; see [MONOCARTA_SPEC.md](MONOCARTA_SPEC.md)
for the plan. No tracking yet: milestone M0 covers frame sources and trajectory evaluation.

## Setup

```bash
uv sync                      # creates .venv from uv.lock
uv run pytest                # run the tests
scripts/download_tum.sh fr1_xyz
```

## Evaluate a trajectory

```bash
uv run python apps/eval_traj.py GROUNDTRUTH.txt ESTIMATE.txt
```

Both files use the TUM format: `timestamp tx ty tz qx qy qz qw`, camera-to-world.
