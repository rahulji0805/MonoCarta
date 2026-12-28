<h1 align="center">Monocarta</h1>

<p align="center"><b>One camera in, a 3D map out.</b></p>

<p align="center">
  <img src="docs/images/demo.gif" alt="A phone video of a desk becomes a 3D map" width="800">
</p>

<p align="center"><i>
A phone video of my desk with the ALIKED + LightGlue frontend. The GIF plays at 2.4x camera speed;
processing took 2.3x as long as the recording. The last part shows the detailed view, which is
computed after the last frame. Nothing in the map is edited by hand.
</i></p>

Monocarta takes a video from one ordinary camera, such as a phone, and works out two things at the
same time: **where the camera was** in every frame, and **what the place looks like in 3D**. This is
called monocular visual SLAM (Simultaneous Localization and Mapping). It needs no depth sensor, no
GPS and no markers.

- **Easy to start:** one command opens a window; choose a video and press Start
- **Live 3D view** that you can turn, zoom and scrub through time
- **Video or live camera**, with stored calibration profiles
- **Export** as PLY point clouds, an optional mesh, and a description of the run
- **Goes on after getting lost:** it starts a new map, and joins it with the first one when it sees a
  known place again
- **Says why it got lost:** every frame without a pose has a reason
- **Three frontends:** classic ORB features on the CPU, learned ALIKED + LightGlue on the GPU, or experimental XFeat (`--frontend xfeat`, requires PyTorch)
- **Written to be read:** tracking, mapping, bundle adjustment and loop closure are implemented
  here in short Python functions
- **Measured, not claimed:** every number comes from a benchmark that one command repeats

**Contents:** [How it works](#how-it-works) · [Results](#results) · [Install](#install) ·
[Use](#use) · [Repository structure](#repository-structure) · [Limitations](#limitations) ·
[Troubleshooting](#troubleshooting) · [Related work](#related-work)

## How it works

The idea in five steps:

1. **Find** points that are easy to recognize in each image.
2. **Match** them with points seen before.
3. **Locate** the camera from those matches.
4. **Extend and refine** the map from the new viewpoint.
5. **Recognize** a place seen earlier, and remove the error that has built up since.

```mermaid
flowchart LR
    S[Frame source<br/>video, camera, images, TUM] --> F[Feature extractor<br/>ORB or ALIKED]
    F --> I[Two-view<br/>initializer]
    F --> T[Tracker<br/>PnP + pose refinement]
    I --> M[(Map<br/>keyframes, points)]
    M <--> T
    T -->|new keyframe| L[Local mapper<br/>triangulate, fuse, cull, BA]
    L <--> M
    L --> C[Loop closer<br/>retrieve, verify,<br/>Sim3 pose graph]
    C --> M
    M --> O[Viewer, recorder,<br/>trajectory]
    M -->|after the last frame| D[Detailed view<br/>plane-sweep stereo]
```

### 1. Features and matching

A feature is a small image spot plus a descriptor, a list of numbers that describes how it looks.
**ORB** finds corners at 8 image sizes and describes each with 256 bits. Plain ORB crowds its points
on a few objects, so only the strongest per grid cell are kept. **ALIKED** is a small neural network
that does the same job, and **LightGlue** is a second network that matches two whole images.

Two descriptors match if they are each other's nearest neighbour and clearly closer than the second
best. Where the camera motion is known, a match must also lie near its epipolar line.

### 2. Starting the map

One image has no depth, so the first map comes from two. The matches between them give the motion,
through an essential matrix or, for flat scenes, a homography. The program refines each possible
motion and takes the best. If two different motions explain the images almost equally well, or if the
camera has not moved enough, it waits for a better frame.

One camera cannot tell a small room nearby from a large one far away. The first map is therefore
scaled so that its median depth is 1, and all lengths are in that unit.

### 3. Tracking

For each new frame, the tracker assumes that the camera keeps moving as before and predicts its pose.
It projects the map points into the image, looks for them near those places, and computes the pose
from the 2D-3D matches: PnP with RANSAC finds it, and Gauss-Newton refines it. The refinement
minimizes the **reprojection error**, the distance in pixels between where a point should appear and
where it was seen.

If this fails, the frame is reported as **LOST**, and the next frames are compared with known
keyframes until the place is recognized. A pose is never invented.

After 30 frames without success, the camera is probably in a new place, and a **second map** is
started. It has its own origin and scale. Each of its keyframes is compared with the first map, with
the same strict checks as for a loop (step 5). When two in a row find the same place, both maps are
joined in one scale. If they never meet, only the map with the most frames is saved, and the output
says which frames are missing.

### 4. Mapping

When too few of the known points are still visible, or after 20 frames, the frame becomes a
**keyframe**. Then the mapper

- triangulates new points with neighbouring keyframes, and rejects those with an uncertain depth,
- merges points that exist twice, and removes points that are rarely found again,
- runs **local bundle adjustment**, which moves the recent poses and their points together until the
  total reprojection error is smallest.

Bundle adjustment has thousands of unknowns, but each point depends only on the cameras that see it.
The Schur complement uses this to eliminate all points first, which leaves a small system with 6
unknowns per camera. A Huber loss limits the influence of wrong matches. The tests compare the
solver with an independent one from SciPy.

### 5. Closing loops

Small errors add up, so after a long walk the map no longer meets its own beginning. For each
keyframe, the loop closer looks for old keyframes with similar descriptors, and accepts one only if
the geometry agrees and two keyframes in a row find the same place. It then measures how much
position, rotation *and scale* have drifted, and spreads the correction over all keyframes with a
pose graph of Sim(3) transforms.

### 6. The detailed view

The map used for tracking holds only a few thousand points. After the last frame the camera poses are
known, so depth can be estimated for almost every pixel. **Plane-sweep stereo** tries 64 depths per
pixel, and keeps the one at which neighbouring keyframes look most alike. Depths that fewer than 3
other views confirm are dropped, which leaves plain surfaces empty instead of filling them with
guesses. This view is for looking only: it never feeds back into tracking or the benchmark.

### Conventions

- `T_cw` maps world to camera coordinates: `X_cam = R_cw * X_world + t_cw`. Names always state the
  direction.
- Geometry uses `float64`, and docstrings state array shapes such as `(N, 3)`.
- Random choices have a fixed, configurable seed, so runs are repeatable.

## Results

The numbers were measured before Monocarta could start a second map. Runs that never lose the camera
for 30 frames give the same result as before; see [docs/findings.md](docs/findings.md).

**Research question:** under low light, how much accuracy do learned features (ALIKED + LightGlue)
gain over ORB, and what do they cost in speed?

**Short answer: it depends on the condition.** On the three long sequences, with the original
images, ALIKED + LightGlue is more accurate than ORB and also faster, but it needs a GPU. In
simulated low light neither is clearly better.

The two frontends do not have the same feature budget: ORB may keep up to 1500 keypoints per image,
and ALIKED up to 1024. On the original sequences both reach that maximum in every frame. ORB with
1024 was not measured, so the accuracy and speed comparisons include the effect of the budget.

ATE is the median of 5 runs, over tracked frames only, so read it with the share of tracked frames:

| Original sequences | ORB: ATE | tracked | ALIKED + LightGlue: ATE | tracked |
|---|---|---|---|---|
| `fr1_xyz` | 1.0 cm | 98% | 1.0 cm | 99% |
| `fr1_desk` | 2.1 cm | 98% | 3.2 cm | 98% |
| `fr2_xyz` | 0.4 cm | 99% | 0.3 cm | 99% |
| `fr2_desk` | 3.7 cm | 99% | 1.2 cm | 99% |
| `fr3_office` | 2.4 cm (one run: 80.5) | 99% | 1.8 cm | 99% |

| Simulated low light | ORB: ATE | tracked | ALIKED + LightGlue: ATE | tracked |
|---|---|---|---|---|
| `fr1_desk`, 6% of the light | 2.0 cm | 98% | 2.0 cm | 76% |
| `fr1_desk`, 2.5% of the light | 2.9 cm | 65% | 2.9 cm | 98% |

| Frames per second | ORB | ORB + CUDA matcher | ALIKED + LightGlue (GPU) |
|---|---|---|---|
| `fr1_desk` | 9.0 | 10.8 | 11.0 |
| `fr2_desk` | 6.3 | 6.6 | 14.7 |
| `fr3_office` | 5.7 | 6.2 | 13.6 |

Measured on a Ryzen 7 7435HS with an RTX 4060 Laptop GPU. All of these are slower than the
30 frames per second of the camera. The table was measured before loop retrieval was made faster, so
ORB now needs less time than it shows; see [docs/profiling.md](docs/profiling.md). For 1500
descriptors the CUDA matcher takes 0.31 ms, against 2.49 ms for OpenCV on the CPU and 0.64 ms for
OpenCV CUDA, copies included.

All tables and plots are in [docs/results.md](docs/results.md), and what they show is discussed in
[docs/findings.md](docs/findings.md).

## Install

| | ORB | 3D viewer | Learned features and detailed view |
|---|---|---|---|
| Linux (x86-64) | yes | yes | yes, with an NVIDIA GPU |
| Windows 10/11 (x86-64) | yes | yes | yes, with an NVIDIA GPU |
| macOS 15+, Apple Silicon | yes | yes | runs on the CPU only, slowly |
| macOS 15+, Intel | yes | no | no |

Monocarta was developed on Linux. The automatic tests also pass on Windows and macOS, but they do not
cover the 3D window, the GPU features or the CUDA matcher, which **have been tried only on Linux so
far**. The GPU features need about 6 GB of disk space and a recent NVIDIA driver.

In a clone, [uv](https://docs.astral.sh/uv/) installs the right Python version and all packages into
the project folder. Nothing else on the computer changes.

### With pip

To use Monocarta without a clone, with Python 3.12 or newer and Git:

```bash
pip install "monocarta[viewer] @ git+https://github.com/rahulji0805/MonoCarta"
monocarta
```

`monocarta-run` and `monocarta-calibrate` then replace `uv run python apps/run_slam.py` and
`uv run python apps/calibrate.py` below. The start screen keeps its results and the camera profiles
in the folder `monocarta-files` in your home directory. The example configs, the benchmark and the
CUDA matcher need a clone, as described next. So do the learned features, because LightGlue is not on
PyPI.

### Windows

In PowerShell:

```powershell
winget install --id Git.Git -e
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Close PowerShell and open it again, so that it finds the new programs. Then:

```powershell
git clone https://github.com/rahulji0805/MonoCarta.git
cd MonoCarta
uv sync --extra viewer        # without an NVIDIA GPU
uv sync --all-extras          # with an NVIDIA GPU
uv run monocarta
```

Run only one of the two `uv sync` lines. The scripts in `scripts/*.sh` need Git Bash, which comes
with Git.

### macOS

In Terminal. The first command asks to install Apple's developer tools, which contain Git:

```bash
xcode-select --install
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Open a new Terminal window. Then, on Apple Silicon:

```bash
git clone https://github.com/rahulji0805/MonoCarta.git
cd MonoCarta
uv sync --extra viewer
uv run monocarta
```

On an Intel Mac there is no package for the viewer. Use plain `uv sync` and the
[command line](#command-line) without `--viewer`.

### Linux

Install Git with your package manager, then:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/rahulji0805/MonoCarta.git
cd MonoCarta
uv sync --extra viewer        # without an NVIDIA GPU
uv sync --all-extras          # with an NVIDIA GPU
uv run monocarta
```

### Optional parts

- **Recording videos** needs `ffmpeg`: `winget install Gyan.FFmpeg`, `brew install ffmpeg`, or your
  Linux package manager.
- **The mesh export** needs scikit-image, which is part of `--all-extras`. To add only this:
  `uv sync --inexact --extra mesh`. It also needs the detailed view, so PyTorch.
- **The CUDA matcher** speeds up ORB a little and needs the CUDA toolkit: [cpp/README.md](cpp/README.md).
- **Docker:** `docker build -t monocarta .` makes a CPU image; its use is described in the
  [Dockerfile](Dockerfile).

## Use

```bash
uv run monocarta
```

1. Choose an example, or press **Open video...** for your own.
2. Press **Start**. The 3D window opens, and the map grows while the video is processed.
3. With an NVIDIA GPU, wait after the last frame: a detailed colored cloud replaces the points. For
   a 22 second video this took about 20 seconds.

Every run gets its own folder in `runs/app`, which **Open results folder** shows. **Stop** ends the run
early and still saves everything. Under **Advanced** you can choose a camera profile, clean-up and
the mesh.

The 3D window has tabs for the free view, the view from the top, from the front, and through the
camera. Next to them are the video with used matches and rejected ones, the number of inliers, and
the tracking status over time.

| Mouse in the 3D window | Effect |
|---|---|
| Left-drag | Turn around the scene |
| Right-drag | Move sideways |
| Scroll | Zoom |

Examples appear once their data is there. For instance, `scripts/download_tum.sh fr1_desk` downloads
a sequence of the TUM RGB-D benchmark.

### Trying it without your own video

Download [monocarta-sample-desk.mp4](https://github.com/rahulji0805/MonoCarta/releases/latest/download/monocarta-sample-desk.mp4)
(4 MB, 20 seconds) and open it in the start screen, or run:

```bash
uv run python apps/run_slam.py --video monocarta-sample-desk.mp4 --viewer --display-cloud
```

Its lens distortion has been removed and its focal length is the one Monocarta assumes, so you can
ignore the warning about a guessed camera. The video is `fr1_desk` of the
[TUM RGB-D benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) (Sturm et al., 2012), under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), undistorted and re-encoded.

### Recording a good video

- Walk slowly **around** the scene and end where you began. Do not only turn on the spot: without
  sideways motion there is no depth.
- Use good light and a scene with texture, such as books, posters or a keyboard.
- Lock focus, exposure and zoom, and turn off video stabilization.

### Calibrating your camera

A video without a calibration gets a guessed camera, so its map may be bent; the program warns about
this. For a better map, film a chessboard at the same zoom and store the result as a profile:

```bash
uv run python apps/calibrate.py board.mp4 --corners 9x6 --save my_phone
uv run python apps/run_slam.py --video room.mp4 --camera my_phone --viewer
```

`--corners` counts the inner corners, where four squares meet. Tilt the board well in all directions:
a low RMS error alone does not prove a good calibration. Profiles are stored in `configs/cameras/`
and also appear in the start screen. A profile is scaled if the video has another resolution, and
refused if it has another aspect ratio.

### Live camera

```bash
uv run python apps/run_slam.py --webcam --camera my_webcam --viewer --export
```

`--webcam 1` chooses another camera. Press Ctrl+C once to stop and save. Processing is slower than a
camera, so it always continues with the newest image and drops the others; move slowly. The number of
dropped images is printed. This was tested with a simulated camera, not yet with a real one.

### Export

Add `--export` to any run. The files appear in the folder given with `--output`:

| File | Content |
|---|---|
| `map.ply` | The points used for tracking: position and color, binary PLY |
| `detailed.ply` | The detailed cloud, with `--detailed` |
| `mesh.ply` | A surface of the detailed cloud, with `--detailed --mesh` |
| `*_cleaned.ply` | Cleaned copies, with the options below |
| `metadata.json` | Git commit, settings, frames, keyframes, loops, point counts, camera source, axes |
| `trajectory.txt` | Camera path in the TUM format (always written) |
| `frames.csv` | Status, matches, inliers and reason of loss per frame (always written) |

MeshLab, CloudCompare and Blender are among the programs that read PLY.

Clean-up is off by default and never changes the map or the raw files: `--clean-outliers` drops points
far from their neighbours, `--clean-radius` drops points with hardly any neighbours, and `--voxel`
thins the cloud out. The mesh is only as complete as the detailed cloud: places seen from few sides
stay open, and fine detail is smoothed.

### Command line

Everything can also be run with a config file. Put `uv run python` before each command:

| Task | Command |
|---|---|
| Run with the live viewer | `apps/run_slam.py --config configs/tum_fr1_desk.yaml --viewer --display-cloud` |
| End with the detailed view | `apps/run_slam.py --config configs/tum_fr1_desk.yaml --viewer --detailed` |
| Choose learned features | `apps/run_slam.py --config configs/tum_fr1_desk.yaml --frontend aliked_lightglue` |
| Choose XFeat (experimental) | `apps/run_slam.py --config configs/tum_fr1_desk.yaml --frontend xfeat` |
| Record an MP4 and a GIF | `apps/record_demo.py --config configs/tum_fr1_desk.yaml` |
| Calibrate a camera | `apps/calibrate.py board.mp4 --corners 9x6 --save NAME` |
| Run on any video | `apps/run_slam.py --video room.mp4 --viewer` |
| Export clouds and a mesh | `apps/run_slam.py --config configs/tum_fr1_desk.yaml --detailed --export --mesh` |
| Show stored camera profiles | `apps/run_slam.py --list-cameras` |
| Measure the time per stage | `apps/run_slam.py --config configs/tum_fr1_desk.yaml --profile` |
| Evaluate a trajectory | `apps/eval_traj.py GROUNDTRUTH.txt ESTIMATE.txt` |
| Repeat the whole benchmark | `scripts/benchmark.py` (needs `--all-extras`; takes hours) |

Trajectories are saved in the TUM format, `timestamp tx ty tz qx qy qz qw`, camera-to-world. Frames
without a pose are written as `# LOST <timestamp>`. Where the time goes is described in
[docs/profiling.md](docs/profiling.md).

## Repository structure

```text
MonoCarta/
├── src/monocarta/          the library
│   ├── system.py           connects all parts; the best place to start reading
│   ├── sources.py          reads videos, image folders and TUM sequences
│   ├── webcam.py           live camera; always gives the newest image
│   ├── camera.py           camera model and lens distortion
│   ├── features.py         ORB features, spread evenly over the image
│   ├── learned.py          ALIKED features and LightGlue matching
│   ├── xfeat.py            optional XFeat features and matching (experimental)
│   ├── place.py            optional EigenPlaces global descriptors (experimental)
│   ├── _torch.py           shared device selection and FP16 autocast helper
│   ├── matching.py         descriptor matching on the CPU or with CUDA
│   ├── geometry.py         poses, triangulation, Sim(3)
│   ├── initializer.py      the first map, from two views
│   ├── tracker.py          the camera pose of every frame
│   ├── map.py              points, keyframes, and who sees what
│   ├── mapper.py           new points, merging, clean-up
│   ├── optimizer.py        pose refinement and bundle adjustment
│   ├── loop.py             loop closure and pose graph
│   ├── dense.py            detailed view (plane-sweep stereo)
│   ├── mesh.py             optional surface of the detailed cloud
│   ├── cloud.py            clean-up of point clouds
│   ├── export.py           PLY files and metadata
│   ├── display.py          denser points for viewing, floor levelling
│   ├── viewer.py           live 3D window (Rerun)
│   ├── diagnostics.py      why frames were lost, and the per-frame table
│   ├── profiling.py        optional timer for every stage
│   ├── recorder.py         draws the demo as MP4 and GIF
│   ├── app.py              start screen
│   ├── quickstart.py       examples and settings behind the start screen
│   ├── calibration.py      camera calibration from a chessboard
│   ├── profiles.py         stored camera profiles
│   ├── config.py           loads the YAML settings
│   ├── paths.py            where files are kept, in a clone or installed
│   ├── commands/           programs behind monocarta-run and monocarta-calibrate
│   ├── evaluate.py         trajectory errors (ATE, RPE)
│   └── degrade.py          simulated low light
├── apps/                   command-line programs
│   ├── run_slam.py         run on a video or dataset
│   ├── record_demo.py      make the demo video
│   ├── calibrate.py        calibrate a camera
│   └── eval_traj.py        compare a trajectory with ground truth
├── cpp/                    optional CUDA matcher in C++, with Python bindings
├── configs/                one settings file per video or dataset
├── scripts/                dataset download, benchmark, report, check of an installed copy
├── tests/                  unit tests, many on a synthetic scene
├── docs/                   design, results, findings, profiling, images
├── .github/workflows/      automatic tests on GitHub
├── Dockerfile              CPU image
├── pyproject.toml          packages and tool settings
└── uv.lock                 exact package versions
```

Two folders appear only on your computer and are not in Git: `data/` for videos and datasets, and
`runs/` for results.

## Limitations

- The scale of the map is arbitrary, as with any single camera without other sensors.
- It needs sideways motion to start, and can lose tracking on plain surfaces or fast turns.
- It is slower than a camera. Mapping and tracking share one thread, so frames that become keyframes
  take much longer than the others, and a live camera loses images meanwhile. Fast motion is
  therefore more likely to fail live than with a recorded video. Mapping in the background was tried
  and [left out](docs/profiling.md): it was faster, but missed loops with ORB.
- When a long recording closes a loop, the whole map is adjusted at once. With ORB on `fr3_office`
  that frame takes about 10 seconds.
- A guessed camera gives a bent map. How much depends on the camera.
- The mesh has holes where the detailed cloud has too few points, and it has no texture images.
- Plain or shiny surfaces, such as walls and screens, stay empty in the detailed view.
- Moving objects are not modelled.
- The low light of the study is simulated, so it only approximates real recordings.

Future work: reliable mapping in the background, and IMU or stereo input.

## Troubleshooting

| Problem | What to do |
|---|---|
| `uv` is not found after installing | Open a new terminal |
| "The start screen needs Tk" | Install it as the message says, or use `apps/run_slam.py`, which works without it |
| "looking for a start" does not end | The video needs sideways motion and texture near its beginning |
| The status says "lost" | Go back to a place seen before, walk more slowly, use more light |
| "2 without a connection; only the longest is saved" | The camera was lost and never came back to a place of the first map. Film such a place again before the end |
| You want to know why it was lost | See the end of the output, or `frames.csv` in the results folder |
| The map looks bent | Calibrate the camera and use its profile; do not change the zoom between recordings |
| "the aspect ratio differs" | The profile was made with another image format. Calibrate again in the format of the video |
| The calibration finds no board | `--corners` counts inner corners: a board of 8x8 squares is `7x7` |
| "cannot open camera" | Close other programs that use it, or try `--webcam 1` |
| `--mesh` needs scikit-image | `uv sync --inexact --extra mesh` |
| The start screen says "This did not work" | The full output is in `log.txt`; press **Open results folder** |
| The detailed view does not appear | It needs `uv sync --all-extras` and an NVIDIA GPU. Check with `uv run python -c "import torch; print(torch.cuda.is_available())"` |
| The first run with learned features is slow to start | It downloads the network weights once |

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
alone and swaps the *features and matcher*.

Methods used: ALIKED (Zhao et al., 2023), [LightGlue](https://github.com/cvg/LightGlue)
(Lindenberger et al., 2023), Umeyama alignment (1991), bundle adjustment after Triggs et al.
(2000), scale-aware loop closure after Strasdat et al. (2010), and the
[TUM RGB-D benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) (Sturm et al., 2012).

## Fork changes

This fork (`Bored008/MonoCarta`, based on `rahulji0805/MonoCarta` `v0.1.0`) adds:

- **Hot-path optimizations:** cached `cKDTree` lookups in `matching.py`, geometric capacity growth and masked `observation_counts` in `map.py`, a reused lock-guarded `ThreadPoolExecutor` in `optimizer.py`, precomputed `T_wc` and masked source selection in `dense.py`, `dt`-scaled velocity prediction in `tracker.py`, and shared FP16 CUDA autocast in `_torch.py`.
- **Optional experimental hooks:** `--frontend xfeat` (`xfeat.py`, Apache-2.0) and `EigenPlacesExtractor` (`place.py`, MIT) with pinned `torch.hub` commit refs. `loop.py` scores global descriptors consistently across candidates and neighbours when present and falls back to local descriptor voting otherwise. `learned.py` passes only `keypoints`, `descriptors`, and `image_size` to `LightGlue`.
- **Cleanup and verification:** removed narration and stale comments, replaced `# noqa: F821` in `diagnostics.py` with `TYPE_CHECKING`, and added unit tests in `tests/test_phase2.py`.

`xfeat` and `EigenPlaces` are not yet benchmarked, wired into `pyproject.toml` extras, or added to `scripts/benchmark.py` and `quickstart.py`.

## Development

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

GitHub Actions runs both on Linux, Windows and macOS. The architecture, the rules and
the targets, met or not, are in [docs/design.md](docs/design.md).

## License

[Apache-2.0](LICENSE). Based on [rahulji0805/MonoCarta](https://github.com/rahulji0805/MonoCarta).
ALIKED (BSD-3-Clause), LightGlue (Apache-2.0), XFeat (Apache-2.0), and EigenPlaces (MIT) are
downloaded, not included. The datasets have their own terms.
