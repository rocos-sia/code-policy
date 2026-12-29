# C-TR-01 offline replay

## v1 → v2

The [v1 snapshot](v1_snapshot.json) records the pre-edit controller parameters, SHA-256 file hashes, and the four v1 seed 4 frame measurements. The policy never loads test images, logs or snapshots. The reported real-time 1× v1 dev scores were 100, 100, 100, 100 and 0. **V2 results below are offline.** No held-out captures were used.

### Why the target passed the arm

The v1 failure occurred before grasping. In `logs/rsi-v12/ctr01_v1_dev_failures/seed_4/trace.jsonl`, all 56 records have 80 mm gripper opening. The logger records every phase change. Only WAIT and HOVER_CHECK appear. The run log gives 2,400 evaluations over 120 simulated seconds and `task_step_budget_exhausted`. The summary reports 145.4 s wall time including overhead and zero target interception.

| Saved pair | Main camera | Wrist camera and trace |
| --- | --- | --- |
| 0005, 0.55 s | Separate tubes near y = −0.017 and −0.462 m. Neither has detected top ink. | No readable digit. The first tube drifts backward. By call 25 the second is gaining at about 0.10 m/s. Both tracks have four misses at call 43. |
| 0051, 5.40 s | The leading tube at −0.040 m is active ID 3. The trailing tube at −0.099 m is ID 4. Both top flags are false despite a curved sticker on the left tube in main. | Wrist horizontal order is reversed. The **right** tube carries **3**. At call 54 both IDs have three misses and the phase reverts to WAIT. By call 75 there are no tracks. |
| 0282, 28.85 s | A carton with 6 is near −0.301 m. Two tubes are still touching downstream. V1 discarded their 1,846-pixel component, whose median row width was 49 px against a 36 px limit. | Only an edge of the tube label is exposed. The off-axis carton is later skipped at call 296 with 6, score 0.901, margin 0.178. |
| 0491, 50.15 s | The two remaining cartons show 6 and 5. | Both labels are off-axis at phase entry. The later aligned read at call 505 is 5, score 0.857, margin 0.255. Both cartons pass downstream. |

The call 51 TCP was still at x = 0.562 m, far from the 0.660 m hover goal. Even if aligned, v1 required 85 mm finger clearance before **reading**. The measured gap was only 59 mm. Running the old OCR separately on that wrist image also abstained. Its gray cutoff of 150 connected the glyph to the dark seam. The trace establishes lost tracking and the later image reproduces the oversized-component rejection. There are no saved frames at calls 43 or 54 to establish the precise pixels at those instants.

### What changed and what the replay proves

* **Detection and ownership.** Wide tube components require two supported flanks and a darker longitudinal valley, measured row by row to account for perspective. Call 282 now yields tube centers +0.478 and +0.421 m. They are already out of reach then. Unresolved wide silhouettes block grasp and return. When two close tubes are visible from above, v2 isolates the two tan wrist bodies, splits between them and assigns reads in decreasing belt y. At call 51 the leading tube abstains and the trailing tube reads 3 with score **0.882** and margin **0.261**. The unrestricted single-body strip alone would not establish ownership.
* **Voting.** A single confident exposure prioritizes inspection of its owner. Routing from wrist OCR needs multiple timestamps, scores of at least 0.70, margins of at least 0.12 and no conflicting votes. A weak or disputed read falls back to inspection. A test starts on the leading tube and supplies the real call 51 pair once, then repeats its timestamp. Only the trailing track gets one vote and it still requires inspection. Synthetic tests put every digit on either side.
* **Clearance.** For a stable isolated pair the hand stays open. One finger lowers over the valley, then moves the neighbour away in 5 mm increments over a planned 50 mm. The nominal pad offset of 47 mm and TCP height of 27 mm are contact assumptions. Motion is bounded by reach, orientation, opening, nearby obstacles, time and two attempts per track. The hand retreats and discards both motion histories. Descent still requires settled fresh observations and more than 85 mm clearance including predicted closing motion. A moving synthetic pair that stays together never triggers CLOSE.
* **Inspection.** Cartons keep the successful v1 exposure correction. A held tube gets both primary and high poses, followed by opposite joint-5 offsets of ±0.80 rad if inconclusive. Pose arrival and fresh exposure gate voting. Each pose contributes at most one verdict. The wider projected tube search handles rotated, cylindrically projected synthetic glyphs. The arm unwinds through the high pose before carrying from the last side, since direct basket IK stalled there in the feedback test. A label visible in only one of the four poses reached DONE for each pose tested.
* **Late arrivals and returns.** The nominal window retains priority for unknown parcels. A late intercept can start through +0.36 m with room for the predicted close by +0.38 m. At +0.36 m, FK after IK at hover, approach, grasp and lift had less than 5 mm position error. This measures reach only. V2 observes belt traffic during inspection and return, reserves a 190 mm gap along predicted paths for five seconds, rechecks while lowering, and raises before replanning. A blocked belt has no occupied fallback. Returned tracks require compatible shape and at most 32 mm prediction error for reassociation.

| Offline control test | Observations and supplied feedback | Result |
| --- | --- | --- |
| v0 dev 3, call 302 | Captured held carton, 64 mm grip, ideal joint feedback | 4 at 0.729 / 0.329 → RETURN_OPEN → WAIT, registered inspected_skip |
| v0 dev 3, call 482 | Same protocol with the second captured carton | 2 at 0.905 / 0.205 → BASKET_RELEASE → DONE |
| v1 dev 4, call 51 | Repeated pair at distinct synthetic timestamps, ideal joints | Selects the trailing tube, keeps fingers open through SEPARATE_SWEEP, retreats and reacquires |
| Continuation after separation | Synthetic tubes at −0.100 and +0.012 m, blank wrist, simulated 50 mm grip after closing | DESCEND → CLOSE near −0.102 m → LIFT → BASKET_RELEASE → DONE |

Each saved pair is only one independent visual sample. Repetition exercises the controller's vote and motion logic. The continuation assumes the neighbour moved and the target stayed graspable. A live Isaac Sim rerun is needed to measure contact, rolling, grip retention, basket support and score.

### V2 verification

The test suite passed 58 tests with no skips. Ruff reported no E9 or F errors. Three repetitions of the captured-image timing test used 11 pairs, 20 calls per pair and a fresh policy per pair. Across 660 calls the mean was **6.805 ms**, p95 **8.807 ms**, maximum **12.492 ms**. This times CPU `model_inference_s`, excluding image decoding, HTTP and simulation. The mean budget is 20 ms. Use the commands below from the repository root. Disabling plugin autoload isolates pytest from a local Dash plugin missing its optional dependency.

```sh
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTEST_ADDOPTS='-p no:cacheprovider' RUFF_NO_CACHE=true
/home/rocos/miniconda3/envs/franka-gpt/bin/pytest -q tests/test_v12_ruabench_live.py
/home/rocos/miniconda3/envs/franka-gpt/bin/pytest -q -s tests/test_v12_ruabench_live.py -k cpu_inference_budget
/home/rocos/miniconda3/envs/franka-gpt/bin/ruff check --select E9,F franka_rsi/rsi/v12_ruabench_live tests/test_v12_ruabench_live.py
git diff --exit-code e6e36c7
```

## v0 → v1 historical replay

The [v0 snapshot](v0_snapshot.json) preserves every controller parameter, source hashes, OCR and tracking thresholds, per-image detections, and recorded phase changes. The controller never loads this file. Official v0 real-time dev scores for runs 0 through 4 were 100, 100, 100, 50, and 0. All results below are offline checks.

### Failure evidence and v1 decisions

**Run 3.** The gripper held a 64 mm carton in each inspection. Paper around the ink in the two main-camera frames measured roughly 135 on the 8-bit scale. The old detector required a surrounding brightness of 180. It abstained on both saved frames. Subsequent votes at calls 318 and 498 favored 1 with weights 5.32 and 2.95, respectively. Both parcels went back to the conveyor.

| Inspection call | Visible digit | v1 score | Margin | Decision for requested 2 |
| --- | --- | --- | --- | --- |
| 302 | 4 | 0.729 | 0.329 | Return to belt |
| 482 | 2 | 0.905 | 0.205 | Lower into basket and release |

The held-face search uses the measured joints and camera projection, estimates local exposure, and normalizes glyph width and height independently. The wrist view of the hidden face contributes no votes. A second, more frontal pose is available when the first view is inconclusive. Repeating each saved pair with distinct timestamps and ideal joint feedback exercises the return and placement branches. Each image supplies just one independent visual sample.

**Run 4.** Three lift attempts ended at 0.4 mm finger separation, well below the 14 mm grip threshold. At call 90 the second parcel prediction was already at y = 0.395 m while the TCP was at 0.356 m. The old controller suppressed nearby measurements below 0.24 m, including the 0.21 m hover and 0.135 m approach. It could act on stale predictions and retained missed tracks. At call 152, two of five tracks had no supporting detection. Both visible tubes subsequently moved about 0.162 m over 7.35 s, approximately 22 mm/s.

| Call | v1 main-camera detection, descending belt y in metres | Visible wrist OCR |
| --- | --- | --- |
| 152 | tube +0.351, tube +0.094, labeled carton −0.463 | 6 |
| 203 | tube +0.514, tube +0.256, labeled carton −0.301 | 6 |
| 367 | labeled cartons +0.168 and −0.300 | 6 on the left, 5 on the right |

The wrist digits here are off-axis at phase entry. The aligned control region correctly abstains on all three pairs. The available images start after the empty grasps. They contain no unambiguous view identifying the requested 3. A live rerun is needed to evaluate pickup and delivery.

V1 measures tube color on the packaging alone, separates sticker detection from identity, and checks oblique wrist views when needed. It tracks at exposure time, requires sustained motion and finger clearance, keeps measuring until final descent, and discards the attempted track after a missed grasp. The replay test injects the two unsupported predictions from call 152 and verifies that only three observed parcels remain. Basket release requires measured position and orientation.

### V1 verification

The v1 tests used seven local pairs under `logs/rsi-v12/ctr01_v0_dev_failures`. Three repetitions of the 140-call captured-image test gave a mean `model_inference_s` of 6.80 ms, p95 8.74 ms and maximum 11.96 ms.
