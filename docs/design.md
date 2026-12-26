# Design

How Monocarta is built, which rules it follows, and which of its original targets it reached. The
[README](../README.md) explains the method, [results.md](results.md) has the numbers,
[findings.md](findings.md) discusses them, and [profiling.md](profiling.md) shows where the time goes.

## Architecture

```text
FrameSource -> FeatureExtractor -> Matcher -> Tracker -> Map
                                                |         ^
                                                v         |
                                          LocalMapper (triangulate, fuse, cull, BA)
                                                |
                                          LoopCloser (retrieve, verify, pose graph, global BA)
```

- `FrameSource`, `FeatureExtractor` and `Matcher` are `typing.Protocol`s, chosen in the YAML config.
  Everything else is a plain class. The tracker does not know which frontend is used.
- `system.py` connects the parts. Tracking, mapping and loop closure run in one thread, so a run with
  the same seed gives the same result.
- Viewer, recorder, exporter, diagnostics and timer only read. They never change the map.
- The detailed cloud, the mesh and the display cloud are for looking only. They are never used for
  tracking or in the benchmark.
- Bundle adjustment is written in NumPy, with a Schur complement. An own solver was preferred to a
  general one from SciPy, which serves as the reference in the tests.
- Loop retrieval compares descriptors directly, without a trained vocabulary. That works for binary
  and float descriptors, and costs time in proportion to the number of keyframes.

### Choices that are easy to break

- `recoverPose` gives a translation of length 1. It is used only for the first map; afterwards, poses
  come from PnP against the map. Adding up such translations would lose the scale.
- The first map may need many attempts: two images without sideways motion are never accepted.
- A lost frame stays lost. No pose is invented for it.
- Two maps have unrelated origins and scales. Until they are joined, their poses and points must never
  be mixed: `Slam.trajectory` covers one map only, and `Slam.finish` chooses the longest at the end.
- Keyframe IDs change when maps are joined, but the `KeyFrame` objects stay. Keep the object, not the
  ID, across frames.
- Phone videos often have a variable frame rate, so stored timestamps are used, not the frame number.
- With a tie in PnP or RANSAC the order of the matches matters. The seed acts through that order.
- `Frame.index` must go up by one per processed frame, also for a live camera, because the motion
  model depends on it.
- `optimizer._dense_product` uses threads, but keeps the order of additions. Faster block formats
  round differently, and would change every benchmark number slightly.

### Smaller decisions

- **Clean-up** runs in a fixed order: outliers, radius, voxels. It works on copies.
- **Reason of a lost frame:** the tracker tries several ways per frame. The reason reported is that of
  the attempt that came furthest. Frames before the first map count as "no map yet", not as lost.
- **Second map:** started after 30 lost frames (`frames_before_new_map` in the `tracker` section), so
  that a short cover is still solved by recognizing the old place. A map that fails within its first
  30 frames is thrown away and never joined. The older map keeps its coordinates in a join.
- **Demo video:** `record_demo.py` never starts a second map, because it draws all frames in one.
- **Camera profiles** are scaled to another resolution, with a tolerance for heights rounded to whole
  pixels. Another aspect ratio is refused, because it usually means another crop of the sensor.
- **Live camera:** a second thread keeps only the newest image. Nothing else runs in it.
- **Mesh:** a distance field from the points, then marching cubes from scikit-image (14 MB). Open3D
  (401 MB, with a web framework) and PyMeshLab (107 MB, GPL) would offer more methods. Holes stay
  open on purpose. Nodes with fewer than 6 points nearby and small loose pieces are trimmed.
- **Timer:** it wraps the methods of one run from outside, so the SLAM code has no timing calls.
- **Background mapping** was tried and left out, see [profiling.md](profiling.md).

## Conventions

- A pose is `T_cw`: `X_cam = R_cw * X_world + t_cw`. The camera centre is `-R_cw^T * t_cw`.
- Names state the direction (`R_cw`, `T_wc`), and never just `R` or `t` in public functions.
- Geometry uses `float64`. Docstrings state array shapes, such as `(N, 3)`.
- Points are undistorted once, when a frame is created.
- Within one map, keyframes and points are referred to by stable IDs, not by their place in a list.
- Per-frame code has no Python loop over keypoints or points.
- Trajectory files use the TUM format: camera-to-world, quaternion order `qx qy qz qw`. `q` and `-q`
  are the same rotation. Frames without a pose are lines of the form `# LOST <timestamp>`.
- Exported clouds use world axes as in the first camera: x right, y down, z forward. Lengths have no
  unit.
- Lengths in clean-up and mesh settings are relative to the scene size, the median distance of the
  points from their middle.

## Evaluation rules

- Never write down a number that was not measured. `docs/results.md` is generated and not edited.
- Timestamps are matched one to one, within 20 ms by default.
- ATE is always given with the share of tracked frames, because losing hard frames makes it look
  better.
- RPE is measured over 1 second, translation and rotation apart, after applying the Sim(3) scale.
  Pairs across a gap are skipped and counted.
- Every setup runs with 5 seeds. The median and the range are reported, including failures.
- Speed is measured with one run at a time, on mains power, without the viewer. Numbers from
  different power profiles are not compared.
- A missed target is reported. Neither the target nor the parameters are changed to hide it.

## Targets

These were set before the code was written.

| Target | Status | Evidence |
|---|---|---|
| ATE below 1e-6 for a scaled and rotated copy of the ground truth | met | `test_scaled_rotated_ground_truth` |
| ATE and RPE agree with `evo` | met | `tests/test_evo_agreement.py` |
| First map without noise: rotation within 0.1 deg, direction within 0.5 deg | met | `test_two_view_accuracy_without_noise` |
| `fr1_xyz`: at least 95% tracked, ATE below 5 cm | met | 98%, 1.0 cm with bundle adjustment; without it, 6.4 cm |
| A phone video runs from start to finish | met | findings, "Phone videos" |
| Bundle adjustment lowers the median ATE | met | on all five sequences |
| Loop closure lowers ATE on a sequence with a loop | met | ORB on `fr3_office`: 15.6 to 2.4 cm |
| No false loops on sequences without one | met | none closed on `fr1_xyz`, `fr1_desk` and `fr2_xyz`, 5 runs per frontend |
| Both frontends run from the config alone | met | benchmark |
| Learned features use less than 6 GB of GPU memory | met | peak of 1.2 GB for the desk video, detailed view and mesh included |
| Export to ONNX (optional) | dropped | not started |
| Low light study, 4 levels, 5 runs each | met | results, "Robustness" |
| Motion blur study | dropped | removed, because its simulation was unrealistic |
| A real low light phone video | not met | not recorded |
| One command regenerates all tables and plots | met | `scripts/benchmark.py` |
| Profile first, and speed up the real bottleneck with CUDA | not met | no profile from that time exists; later ones show that matching between images is not the main cost |
| CUDA matcher equals the CPU matcher | met | `test_cuda_matcher_equals_cpu_matcher` |
| Its speed-up is reported alone and end to end | met | 7.9 times against OpenCV on the CPU, but 1.04 to 1.20 times end to end |
| One command runs the desk demo | met | `apps/run_slam.py --config configs/phone_desk.yaml` |
| Desk and larger objects are recognizable from three sides | not verified | judged by eye only |
| The camera path matches the real walk | not verified | there is no ground truth for the phone video |
| Demo as an MP4 of 30 to 60 s, and a GIF with its speed | met | the MP4 lasts 34 s |
| README, CI on three systems, Dockerfile, license | met | the image was built, and tracked 200 frames of `fr1_xyz` |

## Not in scope

IMU, stereo, texture projection, Gaussian Splatting, ROS and a mobile app.
