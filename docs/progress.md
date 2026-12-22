# Progress of the "improvements" branch

Working notes, updated after every phase. Branch `improvements`, started from `c11c7f0`.

**How to resume:** read this file, then run `runs/improvements/check.sh` (not in Git). It runs all
tests, ruff, and compares the first 300 frames of `fr1_xyz` and `fr1_desk` for both frontends with
the baseline in `runs/improvements/baseline`. The baseline was recorded from `c11c7f0`, twice per
setup, and both runs were byte-identical. So the trajectories must stay **identical**.

| Phase | Status |
|---|---|
| 1 Export and clean-up | done |
| 2 Tracking diagnostics and viewer | done |
| 3 Calibration profiles | done |
| 4 Profiling, background mapping | profiling done; background mapping left out |
| 5 Webcam | done; a real camera needs a manual check |
| 6 Mesh, GUI, docs | done; the live window needs a manual check |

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

## Phase 2: tracking diagnostics and viewer

- New: `diagnostics.py` (reasons, per-frame rows, lost intervals). The tracker only notes what
  happened; no decision depends on it. `run_slam.py` always writes `frames.csv` and prints the
  frames without a pose.
- Decisions
  - The tracker tries several ways per frame. The reason reported is that of the attempt that came
    furthest. With fewer keypoints than the inlier limit the reason is "too few keypoints".
  - Frames before the first map are "no map yet", not lost. Frames of a map that was thrown away in
    its first second are "map discarded".
  - Relocalization starts with the frame after the loss, so the first lost frame has no result.
- Viewer: Rerun 0.47 supports preset views. They are tabs: Map, Top, Front, Through the camera. The
  last one hides path and keyframes, because the eye sits on them.
- Checked: baseline identical; layout and all tabs seen in pictures from Rerun's headless mode.
  Needs manual check: live use of the window (switching tabs while a run is going).
- Problem: Rerun warns that recursive clears are deprecated. That code is older; left as it is.

## Phase 3: calibration profiles

- New: `profiles.py`. `apps/calibrate.py --save NAME` and `--list`; `apps/run_slam.py --camera NAME`,
  `--list-cameras`, and `--video FILE` for a video without a config. The start screen has a list.
- Decisions
  - One YAML file per profile in `configs/cameras/`. The folder is created with the first profile.
  - An existing profile is replaced only with `--overwrite`.
  - Scaling allows for heights rounded to whole pixels. Turned videos get their own message.
  - Examples keep their own camera in the start screen, so the list is active only for own videos.
- Checked: baseline identical; calibrated `board2.mp4` (7x7 inner corners), used the profile for
  `desk.mp4`, and removed it again. The start screen was tested in a hidden window.
- Problem found and fixed: a wrong `--corners` ended in a traceback; it now explains itself.

## Phase 4: profiling and background mapping

- New: `profiling.py`, `--profile`, [profiling.md](profiling.md) with all numbers.
- Decisions
  - The timer wraps the methods of one run from outside, so the SLAM code has no timing calls.
  - Mapping is the largest stage (39% to 44%), so background mapping was built and compared: 2 to 4
    times faster, but with ORB it missed loops and had one very bad run. By the rule "clearly better
    or left out" it is **left out**. The code is kept outside Git, in
    `runs/improvements/async_code` (a patch for `system.py` and `map.py`, and its tests).
- Checked: baseline identical with the profiler; also identical with the background code present but
  switched off, before it was removed.

## Phase 5: webcam

- New: `webcam.py` behind the `FrameSource` protocol; `--webcam [DEVICE]`, `--webcam-size`.
- Decisions
  - A second thread reads the camera and keeps only the newest image. Drops are counted, printed and
    written to `metadata.json`.
  - `Frame.index` counts processed images, because the motion model expects steps of one.
  - The first Ctrl+C ends the run after the current frame and saves everything, also for videos. The
    second one stops at once.
- Checked: baseline identical; tests with a fake capture device, including Ctrl+C with export and an
  unplugged camera. No real camera was opened. Needs manual check: a real webcam.

## Phase 6: mesh, start screen, README

- New: `mesh.py`, `--mesh`, extra `mesh` (scikit-image).
- Mesh options, sizes of the Linux wheels on PyPI in December 2026:

  | Package | Download | License | Remarks |
  |---|---|---|---|
  | Open3D 0.20 | 401 MB, plus Dash, Flask and more | MIT | Poisson and more, ready to use |
  | PyMeshLab 2025.7 | 107 MB | GPL-3 | license does not fit Apache-2.0 well |
  | PyVista with VTK 9.7 | 142 MB | MIT, BSD | |
  | scikit-image 0.26 | 14 MB, plus 3 small packages | BSD | only marching cubes |

  Chosen: scikit-image. The distance field before it is about 100 lines with SciPy. A side effect is
  that nothing is invented: unlike Poisson, holes stay open.
- Decisions
  - Trimmed are nodes with fewer than 6 points nearby, vertices far from any point, and small loose
    pieces. If clean-up is on, the mesh is made from the cleaned cloud.
  - Every run of the start screen has its own folder, `runs/app/<video>-<time>`, with `log.txt`.
  - Stop now sends "stop" to the program, which saves its results; before, it was killed.
  - Export is on by default in the start screen, clean-up and mesh are off.
- Problems found and fixed: the triangles faced the wrong way, and the mask of marching cubes was
  off by one, which left holes. Tests on a sphere cover both.
- Checked: baseline identical; mesh of `phone_desk` (400 frames) seen in a picture; the live camera
  path with a recorded video at camera speed; the start screen seen in pictures; Stop on the real
  program. Needs manual check: a full run started from the window, and opening the folder.

## Final round (branch `final-polish`)

- GitHub: main merged and pushed; pull request 1 is `improvements` into main.
- Loop closure: retrieval and the adjustment after a loop are faster, with identical trajectories.
- The build spec is replaced by [design.md](design.md), which also keeps what was useful in this file.
- README commands were run; listing profiles now says so when there are none.
- Left out: the README section on AI assistance, because the answers were blank.
