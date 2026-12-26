# Findings

What the numbers in [results.md](results.md) say, written by hand. Clean runs cover five TUM
sequences. The low light study covers only `fr1_xyz` and `fr1_desk`, with 5 seeds per condition, and
its low light is simulated.

A motion blur study was removed because its simulation was unrealistic.

## Measured before second maps

All results are from before Monocarta could start a second map after losing the camera, and have not
been repeated. Three clean ORB runs were compared since, on another computer. `fr1_xyz` with seed 0
and `fr1_desk` with seed 1 never lose the camera, and gave exactly the same trajectory. `fr1_desk`
with seed 0 tracks 92% instead of 76%, with an ATE of 3.5 instead of 3.6 cm.

## Feature budgets

The frontends are compared with their default budgets, which are not equal: ORB may keep up to 1500
keypoints per image, and ALIKED up to 1024. These are maximums. `scripts/count_keypoints.py` counted
the keypoints on all frames of the five original sequences: ORB always returned 1500 and ALIKED
always 1024. This was not counted for the low light runs.

ORB with 1024 was not measured, so the accuracy and speed comparisons include the effect of the
budget.

## Original sequences: the learned frontend wins on the long ones

- On `fr2_desk` ALIKED + LightGlue has a third of the ORB error (1.2 against 3.7 cm), and the
  ranges of the 5 runs do not overlap. It is also ahead on `fr3_office` (1.8 against 2.4 cm) and
  `fr2_xyz` (0.3 against 0.4 cm).
- On `fr2_desk` it closed a loop in all 5 runs, and ORB in none. That may explain part of the gap;
  it was not tested separately.
- On the short sequences there is no gain: equal on `fr1_xyz`, and on `fr1_desk` the median is
  worse (3.2 against 2.1 cm) with overlapping ranges.
- ORB is less reliable on `fr3_office`: one run of 5 ended with an ATE of 80.5 cm. The same seed
  is also bad without loop closure (161.5 cm), so the loop did not cause it.

## Bundle adjustment and loop closure

- Bundle adjustment lowers the median ATE on all five sequences, for example from 94.5 to 3.7 cm
  on `fr2_desk`.
- Loop closure lowers the ORB median on `fr3_office` from 15.6 to 2.4 cm. With ORB no loop was
  closed on the other four sequences, so there it changes nothing.

## Low light: no clear winner

- On `fr1_xyz` light makes no difference. Both frontends track 98 to 99% of the frames at about
  1 cm ATE, even with 2.5% of the light left.
- On `fr1_desk` the result is mixed. At 2.5% light ALIKED + LightGlue tracks more (median 98%
  against 65%), but at 15% and 6% it tracks less (76% against 98%). ATE is similar.
- The ranges are wide, because a run either loses the camera on the fast part of `fr1_desk` or
  does not. Five runs are too few to rank the frontends here.

## Phone videos: learned features survive the plain monitor back

Two 22 s walks around my desk, both ending where they began. There is no ground truth, so only
tracking and loop closure can be judged. Two seeds each, with a focal length of 900 px:

| Video | ORB: frames tracked | loop closed | ALIKED + LightGlue: frames tracked | loop closed |
|---|---|---|---|---|
| first take | 97% to 98% | no | 98% | yes |
| second take (the demo) | 78% to 79% | no | 98% | yes |

ORB loses the second take where the plain back of the monitor fills the image. With a focal
length of 850 px it did track that video and close the loop, so this result also depends on the
calibration.

**The calibration is estimated, not measured.** The chessboard was hardly tilted, so its focal
length is not reliable: random halves of the views gave 664 to 1018 px, although the RMS error
was only 0.47 px. The focal length was instead estimated from the desk video by bundle
adjustment, which gave 929 px from two different starting values. The same method gives 706 px
for the first take. The zoom or the stabilization crop probably differed between the takes, but
this was not confirmed.

## Speed

- With a GPU, ALIKED + LightGlue is faster than ORB on every sequence, by up to 2.4 times on
  `fr3_office`. Extraction is not the main reason: it creates less than half as many keyframes on
  the long sequences (180 against 406 on `fr3_office`), and keyframes are the slow frames.
- The speeds were measured before loop retrieval was made faster ([profiling.md](profiling.md)), which
  helps mainly ORB. The comparison with ORB was not repeated.
- Neither frontend reaches the 30 frames per second of the camera.
- The CUDA matcher is 7.9 times as fast as OpenCV on the CPU and 2.0 times as fast as OpenCV CUDA
  for 1500 descriptors, copies included. End to end that is only 1.04 to 1.20 times (one timing
  run each), because most of the time per frame is spent elsewhere.

## Bugs found by the benchmark

A run with simulated motion blur, which is no longer part of the benchmark, stopped with a singular
matrix: a wrong loop candidate made pose refinement diverge until every point was behind the camera.
Refinement now stops in that case and the candidate is rejected
(`test_refine_pose_rejects_a_pose_that_faces_away`).

The ground truth files of `fr2_desk` and `fr2_xyz` repeat a few timestamps. The reader rejected
them; it now keeps the first line of each repeated pair.
