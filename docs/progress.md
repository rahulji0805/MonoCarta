# Progress of the "improvements" branch

Working notes, updated after every phase. Branch `improvements`, started from `c11c7f0`.

**How to resume:** read this file, then run `runs/improvements/check.sh` (not in Git). It runs all
tests, ruff, and compares the first 300 frames of `fr1_xyz` and `fr1_desk` for both frontends with
the baseline in `runs/improvements/baseline`. The baseline was recorded from `c11c7f0`, twice per
setup, and both runs were byte-identical. So the trajectories must stay **identical**.

| Phase | Status |
|---|---|
| 1 Export and clean-up | done |
| 2 Tracking diagnostics and viewer | next |
| 3 Calibration profiles | open |
| 4 Profiling, background mapping | open |
| 5 Webcam | open |
| 6 Mesh, GUI, docs | open |

## Phase 1: export and clean-up

- New: `cloud.py` (filters), `export.py` (PLY, metadata), options of `apps/run_slam.py`.
- Decisions
  - Filters run in a fixed order: outliers, radius, voxels. Lengths are fractions of the scene size,
    which is the median distance of the points from their middle.
  - The camera source is a new top-level config key, `camera_source`. TUM configs say `calibrated`
    (official values), `phone_desk.yaml` says `estimated`, and an uncalibrated video says `guessed`.
  - `--detailed` now also works without the viewer, together with `--export`.
  - `dense.py` shares its voxel averaging with `cloud.py`; its output is identical.
  - Without `--export` nothing new is written.
- Checked: baseline identical; real export of `phone_desk` (300 frames) with no display.
