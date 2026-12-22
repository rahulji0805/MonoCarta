# Monocarta

*One camera in, a 3D map out.*

Monocular visual SLAM in Python, with one C++/CUDA extension for descriptor matching. The input
is a video from one ordinary camera; the output is the camera's path and a 3D point map.

**Research question:** under low light and motion blur, how much accuracy do learned features
(ALIKED + LightGlue) gain over ORB, and what do they cost in speed?

![Demo: the map of a desk grows while the video plays](docs/images/demo.gif)

*A phone video of my desk with the ALIKED + LightGlue frontend, played at 2.5x camera speed;
processing took 2.6x as long as the recording. The path closes a loop where the walk began. The
denser points are the "display cloud", which is for viewing only.*

## Results

**Short answer: it depends on the condition.** On the three long sequences, with the original
images, ALIKED + LightGlue is more accurate than ORB and also faster, but it needs a GPU. In
simulated low light neither is clearly better. Under strong motion blur the learned frontend
loses tracking first.

ATE is the median of 5 runs, over tracked frames only, so read it with the share of tracked frames:

| Original sequences | ORB: ATE | tracked | ALIKED + LightGlue: ATE | tracked |
|---|---|---|---|---|
| `fr1_xyz` | 1.0 cm | 98% | 1.0 cm | 99% |
| `fr1_desk` | 2.1 cm | 98% | 3.2 cm | 98% |
| `fr2_xyz` | 0.4 cm | 99% | 0.3 cm | 99% |
| `fr2_desk` | 3.7 cm | 99% | 1.2 cm | 99% |
| `fr3_office` | 2.4 cm (one run: 80.5) | 99% | 1.8 cm | 99% |

| Simulated conditions | ORB: ATE | tracked | ALIKED + LightGlue: ATE | tracked |
|---|---|---|---|---|
| `fr1_desk`, 6% of the light | 2.0 cm | 98% | 2.0 cm | 76% |
| `fr1_desk`, 2.5% of the light | 2.9 cm | 65% | 2.9 cm | 98% |
| `fr1_xyz`, 16 px blur | 3.1 cm | 73% | 1.0 cm | 29% |
| `fr1_xyz`, 24 px blur | 7.4 cm | 59% | - | 0% |

| Frames per second | ORB | ORB + CUDA matcher | ALIKED + LightGlue (GPU) |
|---|---|---|---|
| `fr1_desk` | 9.0 | 10.8 | 11.0 |
| `fr2_desk` | 6.3 | 6.6 | 14.7 |
| `fr3_office` | 5.7 | 6.2 | 13.6 |

Measured on a Ryzen 7 7435HS with an RTX 4060 Laptop GPU. All of these are slower than the
30 frames per second of the camera. For 1500 descriptors the CUDA matcher takes 0.31 ms, against
2.49 ms for OpenCV on the CPU and 0.64 ms for OpenCV CUDA, copies included.

All tables and plots are in [docs/results.md](docs/results.md). Why the learned frontend fails
under blur, as far as we know, is in [docs/findings.md](docs/findings.md).

## Install

Needs [uv](https://docs.astral.sh/uv/), which also installs Python 3.12.

```bash
uv sync --extra viewer       # ORB frontend and live viewer, runs on the CPU
uv sync --all-extras         # also ALIKED + LightGlue (PyTorch; an NVIDIA GPU is advised)
```

The CUDA matcher is optional and built separately, see [cpp/README.md](cpp/README.md).
Recording a demo needs `ffmpeg`.

## Run

```bash
uv run monocarta
```

Choose an example or your own video and press Start; the 3D map opens and grows while the video
is processed. With an NVIDIA GPU a detailed colored cloud replaces the points at the end, which takes
about 20 seconds more. A video without a calibration gets a guessed camera, so its map may be bent. An
example appears once its data is downloaded, for instance with `scripts/download_tum.sh fr1_desk`.

The same from the command line, with a config file:

```bash
scripts/download_tum.sh fr1_desk
uv run python apps/run_slam.py --config configs/tum_fr1_desk.yaml --viewer --display-cloud
```

| Task | Command (after `uv run python`) |
|---|---|
| Use learned features | `apps/run_slam.py --config configs/tum_fr1_desk.yaml --frontend aliked_lightglue` |
| Show a detailed cloud at the end | `apps/run_slam.py --config configs/phone_desk.yaml --viewer --detailed` |
| Evaluate a trajectory | `apps/eval_traj.py GROUNDTRUTH.txt ESTIMATE.txt` |
| Record an MP4 and a GIF | `apps/record_demo.py --config configs/tum_fr1_desk.yaml` |
| Calibrate a phone from a chessboard video | `apps/calibrate.py board.mp4` |
| Regenerate all results | `scripts/benchmark.py` (needs `--extra learned`; takes hours) |

Trajectories use the TUM format: `timestamp tx ty tz qx qy qz qw`, camera-to-world. Frames
without a pose are written as `# LOST <timestamp>`.

To use your own video, start from [configs/phone_desk.yaml](configs/phone_desk.yaml) and calibrate
the camera with the same zoom. Tilt the chessboard well in all directions: a low RMS error alone
does not prove a good calibration. Lock focus, exposure and zoom, and turn off stabilization.

## How it works

```mermaid
flowchart LR
    S[Frame source<br/>video, images, TUM] --> F[Feature extractor<br/>ORB or ALIKED]
    F --> I[Two-view<br/>initializer]
    F --> T[Tracker<br/>PnP + pose refinement]
    I --> M[(Map<br/>keyframes, points)]
    M <--> T
    T -->|new keyframe| L[Local mapper<br/>triangulate, fuse, cull, BA]
    L <--> M
    L --> C[Loop closer<br/>retrieve, verify,<br/>Sim3 pose graph]
    C --> M
    M --> O[Viewer, recorder,<br/>trajectory]
```

- **Initialization** keeps a reference frame and retries until there is enough parallax. It
  tests poses from both the essential matrix and a homography, so flat scenes work too.
- **Tracking** predicts the pose with constant velocity, searches for map points near their
  projections, and solves PnP. A lost camera is reported as LOST and relocalized against
  known keyframes; poses are never invented.
- **Mapping** triangulates new points, rejects those with uncertain depth, and runs local bundle
  adjustment: Levenberg-Marquardt with a Schur complement, checked against SciPy in the tests.
- **Loop closure** finds candidates by descriptor voting, verifies them with PnP, measures the
  scale drift, and spreads the correction with a Sim(3) pose graph.
- **Frontends** are chosen in the config. The tracker does not know which one is in use.

Everything runs in one thread, one frame at a time.

## Limitations

- The scale of the map is arbitrary, as with any single camera without other sensors.
- It needs sideways motion to start, and it can lose tracking on plain surfaces or fast turns.
- Frames that become keyframes take much longer than the others, because mapping blocks
  tracking.
- The map is a sparse point cloud. The denser "display cloud" and the detailed view (plane-sweep
  stereo on the finished map) are for viewing only: they never feed tracking and are not part of
  any benchmark. Plain surfaces such as walls stay empty in them.
- The camera must be calibrated, and moving objects are not modelled.
- Low light and motion blur in the study are simulated on TUM sequences, so they only
  approximate real recordings.

Future work: IMU or stereo input, surface reconstruction, and mapping in a separate process.

## Related work

- [ORB-SLAM](https://arxiv.org/abs/1502.00956) (Mur-Artal et al., 2015) set the design that this
  project follows: tracking, local mapping and loop closing on ORB features. Monocarta is much
  smaller, written from scratch, and shares no code with it.
- [pySLAM](https://github.com/luigifreda/pyslam) ([paper](https://arxiv.org/abs/2502.11955)) is a
  broad Python/C++ research framework for monocular, stereo and RGB-D input, with many classical
  and learned features, loop-closing methods and dense reconstruction. Monocarta covers one
  narrow path, monocular with two frontends, in code short enough to read in full.
- [DarkSLAM](https://arxiv.org/abs/2206.02199) (Savinykh et al., 2022) brightens images with
  EnlightenGAN before an otherwise unchanged ORB-SLAM2.
- [Twilight SLAM](https://arxiv.org/abs/2304.11310) (Singh et al., 2023) compares combinations of
  low-light image enhancers and SLAM systems.

The last two improve the *image* and keep the rest of the pipeline. Monocarta leaves the image
alone and swaps the *features and matcher*, and it also tests motion blur.

Methods used: ALIKED (Zhao et al., 2023), [LightGlue](https://github.com/cvg/LightGlue)
(Lindenberger et al., 2023), Umeyama alignment (1991), bundle adjustment after Triggs et al.
(2000), scale-aware loop closure after Strasdat et al. (2010), and the
[TUM RGB-D benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) (Sturm et al., 2012).

## Development

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
docker build -t monocarta .  # CPU image, usage in the Dockerfile
```

The plan and the acceptance targets are in [MONOCARTA_SPEC.md](MONOCARTA_SPEC.md).

## License

[Apache-2.0](LICENSE). ALIKED (BSD-3-Clause) and LightGlue (Apache-2.0) are downloaded, not
included. The datasets have their own terms.
