# Monocarta: Build Spec

*One camera in, a 3D map out.* Python package: `monocarta`.

Monocular visual SLAM in Python, with one C++/CUDA extension for the slowest step. Input: a video from one ordinary camera (phone or dataset). Output: the camera's path and a 3D point map, shown live.

**Research question:** under low light and motion blur, how much accuracy do learned features (ALIKED + LightGlue) gain over ORB, and what do they cost in speed?

## 0. The target demo

Everything serves one result: **a real phone video of a desk plays in the corner while a 3D map of that desk appears live beside it.**

`viewer_reference.png` (still) and `viewer_reference.html` (animated) show the look to aim for. They are simulated: copy the design, never the data or code. Every point, pose and counter in our viewer must come from the running system.

The demo is done when:
1. One command runs it: `python apps/run_slam.py --config configs/phone_desk.yaml`
2. The desk, monitor and larger objects are recognizable in the map from at least three viewpoints
3. The camera path matches how I actually walked, without visible jumps
4. It is recorded as a 30 to 60 second MP4 and a README GIF, with playback speed stated on screen if not real time

Real maps are noisier than the reference, with gaps on plain or shiny surfaces. Do not hide that with hand editing.

## 1. How to work with me (read first)

I am preparing for OpenCV GSoC 2027 ("Modular SLAM Integration") and must explain every line in a live interview. So:

1. Build **one milestone at a time**. Stop at the end of each and wait for my go-ahead.
2. Before coding a milestone, give a short plan: files, main functions, the maths involved.
3. After coding, run the tests and show the real output. Never report a number you did not measure.
4. Then ask me 5 viva questions about the code, one at a time. Correct my answers.
5. Leave the functions marked **[ME]** as stubs with a failing test. I write them; you review. Give hints, not solutions, unless I say "show solution".
6. Small readable functions; comments explain *why*. No dead code or speculative features.
7. If an acceptance target is missed, report it and diagnose. Do not loosen the target or tune to a single sequence.
8. Do not copy code from ORB-SLAM2/3 or other GPL projects. Ideas and papers are fine; cite them in the README.
9. Commit in small steps with clear messages. Ask before pushing.

## 2. Environment

- Arch Linux, Ryzen 7 7435HS, RTX 4060 Laptop (8 GB VRAM)
- Python 3.12 in `.venv`, managed by `uv` (commit `uv.lock`); never install into system Python
- NumPy, OpenCV 5.1 (`opencv-python`), SciPy, PyYAML, Matplotlib
- `rerun-sdk` for the live viewer
- PyTorch with CUDA for learned features (M5 only)
- pybind11 + CMake + CUDA toolkit for the extension (M7 only)
- pytest, ruff, type hints on all public functions
- `evo` as a dev dependency only, to cross-check ATE and RPE. It is GPL: run it, never copy its code

Check which versions are installed or packaged before choosing. Tell me the install commands; do not run `sudo` yourself.

## 3. Architecture

```
FrameSource -> FeatureExtractor -> Matcher -> Tracker -> Map
                                                |         ^
                                                v         |
                                          LocalMapper (triangulate, cull, BA)
                                                |
                                          LoopCloser (retrieve, verify, pose graph)
Viewer and TrajectoryWriter only read results.
```

`FrameSource`, `FeatureExtractor` and `Matcher` are `typing.Protocol`s with implementations chosen from a YAML config. The other boxes are plain classes until a second implementation is really needed. Swapping ORB for ALIKED must not require changes in `Tracker`.

```
monocarta/
  pyproject.toml  README.md  configs/
  src/monocarta/      camera.py features.py matching.py geometry.py initializer.py
                  config.py
                  tracker.py map.py optimizer.py loop.py viewer.py evaluate.py
                  sources.py system.py
  cpp/            CUDA extension (M7)
  apps/           run_slam.py, eval_traj.py, calibrate.py
  tests/          unit tests + synthetic scene
  scripts/        download_tum.sh, benchmark.py, plot.py
  docs/           design.md, results.md
```

### Conventions (use everywhere)
- Pose is `T_cw`: `X_cam = R_cw * X_world + t_cw`. Camera centre: `C = -R_cw^T * t_cw`.
- Names state direction (`R_cw`, `T_wc`). A bare `R` or `t` is not allowed in public APIs.
- `float64` for geometry. State array shapes in docstrings, e.g. `(N, 3)`. Points are undistorted once, at frame creation.
- Keyframes and map points are referenced by stable ID, never by vector index.
- Vectorize with NumPy; no Python loops over keypoints or map points in per-frame code.
- Fixed RANSAC seed, configurable, so runs are reproducible.
- TUM trajectory files store `T_wc` with quaternion order `qx qy qz qw`. Invert on read and on write. `q` and `-q` are the same rotation, so compare rotations, never raw quaternions.
- Frames without a pose are written to trajectory files as comment lines, `# LOST <timestamp>`. Other tools skip them; `eval_traj` uses them.

### Evaluation rules (use everywhere)
- Timestamp matching is one-to-one, with a configurable tolerance of 20 ms by default. Report how many frames matched.
- Always report ATE together with the percentage of tracked frames, because losing hard frames makes ATE look better.
- RPE is measured over 1 second, with translation and rotation reported separately. Apply the Sim(3) scale to the estimated translation first. Skip pairs that cross a LOST gap, and report how many pairs were used.

## 4. Known traps (each needs a test)

1. **Monocular scale.** `recoverPose` returns a unit-length translation. Use it only for initialization. After that, track with PnP against the map. Never add up unit translations frame by frame.
2. **Initialization.** Do not assume frames 0 and 1 work. Keep a reference frame and retry until parallax is sufficient; reset the reference if matches drop too low.
3. **Sim(3) alignment.** `Sigma = (1/n) * sum((dst - mean_dst) * (src - mean_src)^T)`, and `var_src` is the mean squared distance of the source points from their mean, not a per-axis variance. With `Sigma = U*D*V^T` and `R = U*S*V^T`, scale is `trace(D*S) / var_src`, equal to `trace(R^T * Sigma) / var_src`, not `trace(R * Sigma)`. Test with a 90 degree rotation and scale 2.0.
4. **Pose direction in bundle adjustment.** The optimizer must receive `T_cw`. Test: perturb a perfect synthetic scene and check that BA recovers it.
5. **Tracking loss.** Do not output invented poses. Mark the frame LOST and try to relocalize.
6. **Video timestamps.** Phone videos often have a variable frame rate. Use the timestamps stored in the video (`CAP_PROP_POS_MSEC`), not `frame_index / fps`. Fall back to fps only if they are missing or not increasing, and log a warning. Apply rotation metadata.

## 5. Milestones

### M0: Skeleton and evaluation
- Package setup, config loading, frame sources: video file, image folder, TUM RGB-D
- TUM trajectory writer; `eval_traj` with ATE RMSE and RPE after Sim(3) alignment
- Synthetic scene generator: random 3D points, known camera path, projected with optional noise and outliers
- **[ME]** `umeyama_sim3()`. It must raise a clear error for fewer than 3 points, zero variance, or points on one line
- After `umeyama_sim3()` is written: compare our ATE and RPE with `evo` on one trajectory with matching settings

**Done when:** all tests pass, including those for the [ME] function once I have written it; ground truth evaluated against a scaled, rotated copy of itself gives ATE below 1e-6; the `evo` comparison agrees.

### M1: Two-view initialization
- ORB with spatially even keypoints; ratio test + mutual matching
- Essential matrix with RANSAC, cheirality check, triangulation; homography check for planar scenes
- Normalize so that median scene depth is 1
- **[ME]** `triangulate_point()` (linear DLT)

**Done when:** on noise-free synthetic data, rotation error is below 0.1 deg and translation direction error below 0.5 deg; initialization works on TUM `fr1_xyz`.

### M2: Tracking and mapping
- Constant-velocity prediction, projection-guided search, PnP RANSAC, pose-only refinement
- Keyframe selection, new point triangulation, bad point culling
- Relocalization after tracking loss
- Basic Rerun viewer from the start: image with keypoints, camera path, keyframes, points. Use it for debugging
- **[ME]** `reprojection_error()` and the keyframe decision function

**Done when:** `fr1_xyz` tracks at least 95% of frames with ATE RMSE below 5 cm. A phone video runs from start to finish.

### M2.5: First demo
Make M2's output look like the reference, then record it.

**Layout and style**
| Element | Look |
|---|---|
| 3D map | Fills the window, background `#0f1115`, faint floor grid `#20242c` |
| Camera feed | Top-left corner, about 30% of the width |
| Points | Real image color; second mode colored by height; new points flash white briefly |
| Camera path | Line shading from blue (start) to orange (now) |
| Keyframes | Small frustums, muted blue `#5b7fae` |
| Current camera | Larger frustum, orange `#ffb74d` |
| Tracking rays | Very faint orange lines from the camera to points it is tracking |
| Feed overlay | Green dot = matched to the map, orange dot = not yet mapped |
| Counters | Status, points, keyframes, ms per frame |

- Save the Rerun blueprint in the repo. If Rerun cannot do an item, say so and propose the closest option
- The map has no gravity direction, so fit the dominant plane and rotate it to be the floor **for display only**
- **Display cloud:** tracking maps are sparse. Add an optional pass that triangulates extra matches between keyframes using their estimated poses, with reprojection, parallax and outlier checks. It is for display only: it never feeds tracking, is excluded from benchmarks, and is labelled "display cloud" in the UI
- Recorder with a slow orbit camera that exports MP4 and GIF
- The viewer can be turned off, and is off during benchmarks

**Done when:** `fr1_desk` and my own desk video both produce a recording, and section 0 items 1 and 2 hold. Items 3 and 4 are finalized in M8, after bundle adjustment.

### M3: Local bundle adjustment
- `scipy.optimize.least_squares` with a sparse Jacobian, sliding window, Huber loss, fixed keyframes to hold the gauge
- Runs synchronously at first. Move it to a separate process only if profiling shows it blocks tracking (threads will not help much because of the GIL)
- If SciPy is too slow after profiling, propose `pyceres` or GTSAM and wait for my approval
- **[ME]** the analytic Jacobian of the reprojection error, checked against finite differences

**Done when:** median ATE over the TUM sequences below improves over M2, with a before/after table, and BA time per keyframe is reported.

### M4: Loop closure
- Place retrieval (choose a permissively licensed method and justify it), geometric verification, Sim(3) pose graph
- **[ME]** the pose-graph residual

**Done when:** a sequence with a real loop shows lower ATE with loop closure on, and no false loops occur on sequences without one.

### M5: Learned features
- ALIKED extractor and LightGlue matcher in PyTorch on the GPU, behind the existing interfaces
- Verify the license of code **and** weights; avoid non-commercial ones
- Optional: export to ONNX and check it matches PyTorch on 10 image pairs (relevant to OpenCV's DNN module)

**Done when:** both frontends run from config alone, and VRAM stays under 6 GB.

### M6: Robustness study
- Degrade TUM sequences at 4 fixed levels each: darkening with sensor noise, and motion blur
- Compare ORB and ALIKED + LightGlue on ATE, % of frames tracked, and ms per frame
- 5 runs per setup; report median and spread, including failures
- Also record a real low-light phone video as a qualitative check

**Done when:** `scripts/benchmark.py` regenerates every table and plot in `docs/results.md` with one command.

### M7: CUDA speed-up
- Profile first (`cProfile`, `py-spy`, then Nsight) and pick the real bottleneck from the data
- Write one custom C++/CUDA kernel for it, exposed to Python with pybind11 (likely candidate: brute-force Hamming matching)
- Compare with optimized OpenCV CPU **and** OpenCV CUDA, including transfer time

**Done when:** results match the CPU version exactly or within a stated tolerance, and the speed-up is reported end to end as well as kernel-only.

### M8: Release
- README "Related work" section: Twilight SLAM, DarkSLAM, pySLAM, ORB-SLAM, and how Monocarta differs. No "first" or "real-time" claims without evidence
- README: demo GIF, architecture diagram, results, limitations, one-command install
- GitHub Actions CI (CPU tests + ruff), Dockerfile, license
- Final demo video that meets all of section 0

## 6. Data

TUM RGB-D (RGB only): `fr1_xyz`, `fr1_desk`, `fr2_xyz`, `fr2_desk`, `fr3_long_office_household`. Take the intrinsics from the official dataset page, per camera. Do not commit datasets to git.

Phone: 1080p, 30 or 60 fps, 30 to 60 seconds, one slow loop around the desk ending where it began. Move sideways, do not only rotate in place. Use a textured scene (books, posters, keyboard) and good light. Calibrate with a chessboard. Lock focus, exposure and zoom, and turn off video stabilization, as it breaks the camera model.

## 7. Out of scope

IMU, stereo, dense reconstruction, Gaussian Splatting, ROS, a mobile app. Suggest them in the README as future work only.

## 8. Minimum version

If time runs short, ship **M0 to M3 (including M2.5), M5, a reduced M6, a small M7, and M8**. Skip M4 first. Keep at least a small version of M7, since it is the only C++ in the project.

---

**Start now:** read this spec, open `viewer_reference.png`, list anything unclear or wrong in it, check my environment, then propose the plan for **M0 only**. Do not write code until I approve.
