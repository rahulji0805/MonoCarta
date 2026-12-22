# Where the time goes

Measured with `apps/run_slam.py --profile`, which is off by default. It prints a table and writes
`profile.json`. Times are wall-clock, and a stage includes the indented stages below it.

**Conditions:** Ryzen 7 7435HS, RTX 4060 Laptop GPU, mains power, platform profile `max-power`, one
full run per row, one run at a time, no viewer. The browser and the desktop were open. The speeds in
the README were measured in another power profile, so do not compare them with these.

## Share of the total time

| Sequence | Frontend | ms per frame | extraction | tracking | mapping | of which BA | loop closure | relocalization |
|---|---|---|---|---|---|---|---|---|
| `fr1_desk` | ORB | 98.2 | 11.5% | 20.8% | 38.5% | 18.0% | 10.2% | 17.4% |
| `fr1_desk` | ALIKED + LightGlue | 89.6 | 15.9% | 16.8% | 41.4% | 17.4% | 4.4% | 19.4% |
| `fr3_office` | ORB | 145.5 | 6.9% | 20.5% | 43.7% | 17.4% | 28.7% | - |
| `fr3_office` | ALIKED + LightGlue | 68.8 | 19.5% | 29.0% | 40.4% | 16.2% | 10.5% | - |

Matching happens inside several stages. Triangulation takes 8% to 18% of the total, most of it
matching.

## What this shows

- **Mapping is the largest stage** in all four runs. Together with loop closure it takes 46% to 72%.
  This work happens only at keyframes, so the median frame (34 to 47 ms) is much faster than the
  mean.
- Bundle adjustment alone is only 16% to 18%. Moving just that to the background would give at most
  8.3 to 17.3 frames per second instead of 6.9 to 14.5.
- With ORB on `fr3_office`, loop closure takes 29%, nearly all of it in matching.

## Background mapping: tried and left out

Because mapping is the bottleneck, a version was built in which mapping and loop closure run in a
second thread. That thread worked on its own copy of the map, which was taken over between two
frames. The tests for loop closure, removed keyframes, lost frames and shutdown passed.

Three seeds each, median (lowest to highest). ATE is over tracked frames only.

| Sequence | Frontend | Mode | Frames per second | Tracked % | ATE in cm | Runs with a loop closed |
|---|---|---|---|---|---|---|
| `fr1_desk` | ORB | sync | 9.1 (9.0 to 10.3) | 97.7 (76.2 to 98.0) | 2.2 (1.7 to 3.6) | 0 of 3 |
| `fr1_desk` | ORB | async | 26.8 (20.2 to 27.0) | 97.7 (52.4 to 98.0) | 2.9 (2.2 to 46.7) | 0 of 3 |
| `fr1_desk` | ALIKED + LightGlue | sync | 10.4 (10.4 to 11.1) | 96.4 (75.7 to 98.0) | 3.2 (1.9 to 3.5) | 0 of 3 |
| `fr1_desk` | ALIKED + LightGlue | async | 23.7 (20.0 to 24.6) | 95.8 (74.9 to 98.4) | 2.1 (2.1 to 2.5) | 0 of 3 |
| `fr3_office` | ORB | sync | 6.9 (5.8 to 7.0) | 98.7 (86.4 to 98.7) | 2.4 (2.0 to 80.5) | 3 of 3 |
| `fr3_office` | ORB | async | 27.7 (26.0 to 27.9) | 98.7 (98.7 to 98.7) | 4.8 (2.0 to 26.8) | 1 of 3 |
| `fr3_office` | ALIKED + LightGlue | sync | 14.4 (14.2 to 14.4) | 98.7 (98.7 to 98.7) | 1.8 (1.7 to 1.8) | 3 of 3 |
| `fr3_office` | ALIKED + LightGlue | async | 27.9 (27.4 to 28.0) | 98.7 (98.7 to 98.7) | 1.7 (1.6 to 1.8) | 3 of 3 |

It is about 2 to 4 times faster. The rule set beforehand was to keep it only if it is clearly
better in speed, tracked share and ATE together, and it is not:

- With ORB it closed the loop in only 1 of 3 runs on `fr3_office`, and its worst run on `fr1_desk`
  tracked half of the frames with an error of 47 cm.
- It creates fewer keyframes, because the second thread is often still busy. A likely reason for the
  missed loops, not tested, is that a loop needs two keyframes in a row to agree.
- Results would no longer be repeatable.

With ALIKED + LightGlue accuracy was about the same at 2 times the speed. Three seeds on two
sequences are too few to base an exception on, but this is the place to continue.
