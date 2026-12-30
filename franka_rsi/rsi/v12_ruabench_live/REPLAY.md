# C-TR-01 offline replay

## v4 → v5

**Both v4 runs lost the confirmed trailing tube's identity during the same upstream sweep.** The post-sweep detection was far enough from its belt-only prediction to start a new track. Real-Time lost the gap while waiting for another look. Offline appears to have picked and then returned the target itself.

### Evidence from seed 42

I checked all 1,579 Real-Time and 3,200 Offline rows under `logs/rsi-v13/ctr01_v4_s42_diag`, the server phase logs, both result JSONs per run and the summaries. Both runs exhausted the 160 s budget with zero rejected replies and zero limit violations. Each has six main/wrist pairs. The last PNGs are LOWER calls 131 and 267. The later keyframe names have no corresponding files. The captured wrist images confirm carton 1 at calls 20 and 31. At 124 and 256 the main detections in descending Y are a carton and two tubes. The wrist shows a partial sticker on the trailing tube. Neither the post-sweep OCR nor the held face can be independently checked from these PNGs.

| Event | Real-Time | Offline |
| --- | --- | --- |
| First two distinct pair reads on trailing ID 3 | Calls 113–114, 11.55–11.65 s, digit 2 at 0.801 and 0.817 | Calls 232–233, 11.55–11.60 s, digit 2 at 0.866 and 0.919 |
| ALIGN / LOWER / SWEEP / RETREAT / WAIT | 125 / 131 / 138 / 163 / 169 | 257 / 267 / 277 / 326 / 335 |
| First new observation | Call 170 at 17.35 s. ID 3 was at +279 mm one call earlier. Unknown ID 4 appears at +193 mm, neighbor ID 2 at +328 mm. | Call 336 at 16.75 s. ID 3 was at +266 mm one call earlier. Unknown ID 4 appears at +202 mm, ID 2 at +314 mm. |
| End of tracking | No tracks from call 301 at 30.95 s | No tracks from call 891 at 44.50 s |

The v4 hand completed a 70 mm commanded stroke. Both histories were cleared, but the predicted tube center still advanced as if only the belt had moved it. Both displacements exceeded the 32 mm identity gate. Track IDs and parcel digits are independent.

**Real-Time, 0/100.** ID 4 entered HOVER_CHECK at 17.80 s. The first `[2, 0.834, 0.215]` is call 177 at **18.10 s**. It passed the score and margin gates but contributed at most 1.0 toward the required 1.6. The track stayed unknown. V4 logged its last reading even on calls with no new OCR. At call 185 (19.00 s), ID 4 was present at +282 mm, below the +365 mm hover cutoff, with zero misses. ID 2 at +362 mm was now only 80 mm away. The partner branch rejected another sweep because ID 4 was moving at 75.8 mm/s versus 21.2 mm/s for ID 2. Both the 40 mm/s settling limit and 10 mm/s relative-speed limit failed. Once motion settled, the pair was blocked near the exit with insufficient stroke room. WAIT persisted through 159.90 s. No intercept was credited.

**Offline, 50/100.** ID 4 entered hover at 17.20 s, approached without a wrist verdict at 18.45 s, closed at 19.75 s and lifted with a roughly 49 mm grip. The primary view gave no verdict. Calls 488, 491 and 492 scored 0.616, 0.614 and 0.630 for 4 in one high pose. The repeated weak match triggered RETURN_HOVER. ID 5 was registered as `inspected_skip` at +238 mm at 27.85 s. At WAIT entry (28.30 s) the other tube was already at +569 mm. Only the returned tube remained at 28.35 s. There was no second reachable tube to select. Both result files award **35 for target interception and 15 for other parcels retained**, with zero support, release and finish points. The evaluator does not timestamp the intercept. The single lift, pair order and pre-sweep confirmations strongly suggest a misread of the lifted target.

**V2 comparison.** The 24-row `ctr01_v2_diag/rt_seed_42_pass` trace goes from LOWER to RETREAT without a logged sweep. Call 124 shows an unobstructed trailing 2 at about +140 mm with a 97 mm tracked gap. The saved wrist image reads 2 at 0.918 / 0.290. V2 entered APPROACH at 14.05 s, DESCEND at 14.60 s, CLOSE at 15.50 s and BASKET_RELEASE at 22.60 s. The reported 45 s is wall time. The summary gives 100/100.

### V5 changes

* The planner projects **both** centers through the 4.5 s contact budget and reserves 1.6 s for intercept. If a stroke would exhaust reach, it checks the other free side. The existing 50/70 mm stroke, contact limits and obstacle checks remain.
* Only a completed stroke on a confirmed target tube can correct its prediction. The first fresh view after retreat must arrive within the exposure window, with the original partner within 20 mm, the moved body within 25 mm of the measured belt-relative stroke prediction, matching shapes, a gap above 85 mm and no ambiguous third body in the swept corridor. The ordinary association gate stays at 32 mm. No votes are copied to a new ID.
* A validated target can approach at 110 mm height while rebuilding its motion history. Descent still requires five observations over at least 450 ms, stable velocity, fresh imagery and measured and projected clearance above 85 mm. During that descent only, the 7 mm residual check uses the fitted line's intercept. The first step goes to 95 mm to keep the view open. The first close command goes out on the callback that verifies the grasp pose.
* An aligned, fresh, uncontested target read at score ≥0.80 and margin ≥0.18 starts APPROACH immediately on a clear track. Direct basket routing still needs corroboration. The next distinct aligned exposure can confirm the digit while the hand is leaving hover. Otherwise the policy inspects the lifted parcel. V5 traces report only the current callback's OCR and flag `sweep_intercept`.
* A held tube verdict supported only by weak matches from one pose gets flank views. A digit needs a supporting read at ≥0.70 / 0.12 or agreement between poses. An unread returned tube gets a wrist check even if the grazing camera sees no label. A blank retry ends without a blind lift. A confirmed non-target stays excluded.

### Replay verification

Tests begin at 11.10 s with the previously confirmed carton skip. They use the recorded clocks, available keyframes, the first two distinct pair OCR events and downward IK fitted to the recorded TCPs. Missing detection inputs are approximated by undoing the image-age prediction and 25% prediction blend on rounded centers. Both runs reproduce the logged phases through retreat. After retreat, the tests apply 60% joint response with zero or one callback of extra delay. They use the original belt observations while visible, then assume a retained 50 mm grip. These are controller tests with simulated feedback.

| Clock / extra delay | APPROACH | DESCEND | First close command | Absolute Y error vs logged center | Gap | DONE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Real-Time / 0 | 17.35 s | 17.80 s | 18.20 s | 0.6 mm | 130 mm | 24.05 s |
| Real-Time / 1 | 17.35 s | 17.80 s | 18.30 s | 10.1 mm | 124 mm | 26.50 s |
| Offline / 0 | 16.75 s | 17.20 s | 17.40 s | 6.9 mm | 116 mm | 20.75 s |
| Offline / 1 | 16.75 s | 17.20 s | 17.45 s | 3.4 mm | 116 mm | 22.00 s |

Separate tests isolate the call 177 read at fixed clear geometry and replay the weak held votes. Return tests use the recorded release trajectory and supply the readable v2 wrist frame at alignment. The unread case reaches CLOSE at 29.05 s. A confirmed return plus a **synthetic distinct reachable target** reaches CLOSE on the other track at 29.25 s. The v3 continuation now supplies its repeated wrist frame through the first APPROACH exposure at the same physical reading pose. Its confirmation and delivery assertions are unchanged.

**106 tests passed** (89 existing cases plus 17 new cases), with no skips. Ruff passed E9 and F. The 45-pair CPU check includes all 12 v4 pairs. Over 900 callbacks the mean was **4.36 ms**, p95 8.68 ms, maximum 18.24 ms. The 15 ms limit applies to the mean. Timing excludes PNG decoding, HTTP and physics. Run from the repository root.

```sh
export PYTHONDONTWRITEBYTECODE=1 RUFF_NO_CACHE=true
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/rocos/miniconda3/envs/franka-gpt/bin/pytest -q -p no:cacheprovider tests/test_v12_ruabench_live.py
/home/rocos/miniconda3/envs/franka-gpt/bin/ruff check --select E9,F franka_rsi/rsi/v12_ruabench_live tests/test_v12_ruabench_live.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/rocos/miniconda3/envs/franka-gpt/bin/pytest -q -p no:cacheprovider tests/test_v12_ruabench_live.py -s -k cpu_inference_budget
```

Only tests read logs. Runtime inputs remain HTTP observations and public geometry. No held-out runs were opened. The reported v4 baseline is Real-Time dev 5/5 and Offline seed 3 at 100. **No v5 live score is available.** The local NVIDIA driver was unavailable. Grip retention, contact response, placement and preservation of live scores require official runs.

## v3 → v4

**Live v3 evidence, local v4 checks.** The reported v3 Real-Time development result was 5/5, including seed 4, and Offline seed 3 scored 100. The seed 42 summaries give 0 Real-Time and 50 Offline. No v4 Isaac Sim score is available. The local GPU driver was unavailable. The controller uses the HTTP observations and public geometry. Only tests read captures. No held-out runs were used.

### What went wrong on seed 42

I compared both traces, server phase logs and summaries in `logs/rsi-v13/ctr01_v3_s42_diag` with `ctr01_v2_diag/rt_seed_42_pass`. The v3 traces have 1,585 and 3,200 rows. Each directory contains six main/wrist PNG pairs. The last files are calls 90 and 177. Later keyframe names in the traces have no corresponding images in these captures. Neither v3 run had a rejected reply or limit violation.

| Evidence | Real-Time | Offline |
| --- | --- | --- |
| First attempted alignment | Call 89, 9.15 s. Main shows a carton and two tubes at +205, +140 and −219 mm. Wrist shows carton 1 beside a tube and the incoming 2 farther right. | Call 176, 8.75 s. Main centers are +196, +132 and −268 mm. The centered digit belongs to carton 1. |
| Aborted alignments before the sweep | Calls 89, 99, 109. The fourth hover returns directly to WAIT at 114 after one vote for 2 on ID 3. | Calls 176, 186, 197, 208, 219, 231. ID 3 receives two votes for 2 at 233–234. |
| Actual separation of two tubes | LOWER 146, SWEEP 153, RETREAT 170, WAIT 176 at 18.05 s. | LOWER 291, SWEEP 301, RETREAT 334, WAIT 343 at 17.10 s. |
| First fresh track after retreat | Call 177 replaces ID 3 with unknown ID 4 at +238 mm. The adjacent tube is at +347 mm. | Call 345 replaces ID 3 with unknown ID 4 at +213 mm. The adjacent tube is at +325 mm. |

**The early pair was real.** Its 64–65 mm center gap blocks the open fingers. V3 treated an aligned view of a blocked parcel as sufficient to enter SEPARATE_ALIGN. Only on the next call did it check the sweep corridor. At calls 90 and 177, the fast tube is 375 and 427 mm behind the seam. Projecting the relative motion for 4.5 s puts it 131 and 44 mm *past* the seam. Pushing that way would cross its path. The other body is a carton. WAIT immediately selected the same blocked tube again.

**V2 also attempted separation.** The passing trace goes through ALIGN 81 → LOWER 87 → RETREAT 113 without a sweep. V2 had labeled the carton as a tube. Call 124 shows a readable trailing 2 with about 97 mm clearance, followed by DESCEND at 135 and BASKET_RELEASE at 207. The evidence cannot tell us whether the earlier contact helped create that gap.

**The long WAIT followed a missed intercept.** V3 commanded 50 mm against belt motion. The observed displacement after retreat exceeded the 32 mm identity gate, so the replacement track correctly had no inherited votes. Real-Time reacquired ID 4 and entered HOVER_CHECK at 188 (19.30 s), by which time the TCP had returned toward standby at x = 505 mm. The 109 mm gap shrank to 88 mm, only 82 mm after projecting closing motion for 0.65 s, then to 80 mm by 190. At 208–209 another alignment failed. Its projected endpoint was +400 mm against a +360 mm limit. ID 4 was already at +363 mm. The last WAIT spans 21.45–159.95 s. All tracks are gone from call 300 onward. The old active ID was left in the trace. No mass skip or frozen observation clock is evident.

**Offline lost the placement points.** V3 first revisited the blocked neighbor at 355, then read 2 on ID 4 at 392–393, closed at 412 and carried a roughly 50 mm grip. The evaluator awarded 35 for target interception and 15 for retaining the others. It reports `inside=0`, `basket_supported=1`, `all_other_parcels_returned=1` and no stable-release credit. At 507 the TCP was 16 mm off center at z = 52 mm, near the 46 mm rim. The old 18 mm spherical tolerance admitted release at 510 with 7.1 mm lateral error and z = 34 mm. The TCP continued down to 28 mm as the hand opened. V2 entered release at 4.2 mm lateral error and z = 29 mm. Rim contact or rolling out is plausible. The precise resting pose is unknown. DONE at 26.80 s only records the end of the arm motion.

### V4 decisions and replay results

* Selection, hover and alignment now check both motion histories, relative speed, opening clearance, attempts, the free side and reach before committing. A gap about to open gets time to clear. An incoming pair can be watched from above. Grasp still requires measured and projected clearance over 85 mm. The ordinary neighbor sweep remains 50 mm. If the selected outside body itself must move upstream, the planner adds up to 20 mm of rebound allowance within the same contact deadlines, rate and measured travel limits.
* For two seconds after separation, the wrist can stay over the search area while the tracker rebuilds fresh histories. The expected displacement only aims the camera. It cannot supply identity, a velocity history or permission to close. WAIT clears stale active and partner IDs.
* Tubes follow short vertical IK segments through the rim in both directions. The default drop goal is 10 mm. Release requires measured XY error ≤5 mm, height error ≤7 mm and both orientation dot products ≥0.998 for 150 ms, with another check before the first open command. A six-second timeout retries from hover with the fingers closed. Carton placement and the held-carton return filter retain their v3 behavior.

The tests use the actual PNG pairs at the first hover, alignment and abort. For missing frames they approximate detections from logged filtered centers, reversing the last image-age prediction. They supply the established carton skip, blank missing wrist views and simulated joint feedback. Trace rows omit the original joint vectors. The replay cannot reproduce every detector sample or contact.

| Local check | Result |
| --- | --- |
| Incoming traffic on both clocks | One alignment, on the trailing tube. LOWER at 13.60 s Real-Time and 13.20 s Offline with 60% joint response. |
| Original v3 post-retreat motion replayed separately | Real-Time observes ID 4 at 19.30 s, declines the reclosed gap and responds to a synthetic later arrival. **The old motion provides no safe late rescue.** Offline goes to ID 4 before the blocked neighbor and reaches DESCEND at 18.90 s with inspection required. |
| Simulated continuation after the earlier LOWER | With 41 mm contact height, 18 mm of lost sweep travel, subsequent steady belt motion, repeated aligned v2 call 124 wrist imagery and simulated 50 mm grip retention, both clocks reacquire, close and reach DONE. Each repeated PNG is only one independent visual sample. Rebound and label visibility remain live uncertainties. |
| Offline basket path | Assuming ideal diagonal orientation, v4 keeps the fingers closed through recorded calls 481–512. Simulated convergence permits release at z ≈ 11 mm. A one-callback delay with 40% response at 50 ms or 18% at 100 ms keeps XY error under 5 mm below 80 mm height. The slower case needed 5.1 s to enter release. A final pose disturbance cancels opening. |
| Preservation checks | The existing seed 4 call 57 tests still sweep forward with compliant contact, require fresh clearance and close on the trailing tube. Offline seed 3 call 924 still yields one RETURN_OPEN and one inspected skip. Live success rates and basket scoring require an official rerun. |

### V4 verification

The five initial replay cases failed on v3. **89 tests passed** including all 80 previous cases. Ruff passed E9 and F. Timing used 33 captured pairs including all 12 new pairs, 20 callbacks each. Mean CPU `model_inference_s` was **3.73 ms** over 660 calls, p95 6.82 ms and maximum 9.43 ms. The mean limit is 15 ms. PNG decoding, HTTP and simulation are excluded.

```sh
export PYTHONDONTWRITEBYTECODE=1 RUFF_NO_CACHE=true
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/rocos/miniconda3/envs/franka-gpt/bin/pytest -q -p no:cacheprovider tests/test_v12_ruabench_live.py
/home/rocos/miniconda3/envs/franka-gpt/bin/ruff check --select E9,F franka_rsi/rsi/v12_ruabench_live tests/test_v12_ruabench_live.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/rocos/miniconda3/envs/franka-gpt/bin/pytest -q -p no:cacheprovider tests/test_v12_ruabench_live.py -s -k cpu_inference_budget
```

## v2 → v3

The [v2 snapshot](v2_snapshot.json) was written before editing. Its 20 parameter values and 10 SHA-256 hashes match revision `8d10eb5`. All v3 results below are local observation and feedback tests. **No v3 Isaac Sim score has been measured.** The runtime has no mode, seed, file or simulator-state input to its decisions. Only the tests load captures.

### What differed between the two clocks

I compared the four `trace.jsonl`, `run.log` and `summary.json` files and processed all 34 PNGs under `logs/rsi-v13/ctr01_v2_diag/`. The traces contain phase changes and periodic samples. They omit most callbacks, original arm joint vectors and per-call exposure timestamps. The runner reports a 20 Hz control contract in every case. The policy callback interval is a separate measurement.

| v2 capture | Score | Trace rows | Last logged call / sim seconds | Mean / max image age in runner log (ms) |
| --- | ---: | ---: | ---: | ---: |
| offline_seed_42 | 0 | 103 | 2400 / 119.95 | 16.38 / 26.36 |
| rt_seed_42_pass | 100 | 24 | 207 / 22.60 | 11.76 / 35.35 |
| offline_seed_3 | 0 | 348 | 2400 / 119.95 | 17.31 / 28.02 |
| rt_dev_seed_4 | 0 | 64 | 1175 / 118.90 | 11.30 / 46.75 |

Every pair of consecutive Offline rows gives 50 ms per call from Δt / Δcall. Real-Time seed 42 averages 110 ms per call through release, with 250 ms between calls 124 and 125. Neither seed 42 run reports a rejected reply or limit violation. The logged ages are all within the runner's 250 ms budget. There is no evidence that stale images alone caused either failure.

The table aligns all seed 42 rows by phase, with repeated samples on one line. Each entry is call / simulated seconds.

| v2 phase or event | Offline | Real-Time |
| --- | --- | --- |
| WAIT → HOVER_CHECK | 1/0, 10/0.45, 25/1.20 | 1/0, 5/0.50 |
| WAIT after reading 1 | 29/1.40, 50/2.45, 75/3.70, 100/4.95, 125/6.20 | 19/2.10, 25/2.85, 50/5.50 |
| HOVER_CHECK on ID 4 | 141/7.00, 150/7.45 | 66/7.10, 75/8.10 |
| SEPARATE_ALIGN | 162/8.05 | 81/8.70 |
| SEPARATE_LOWER | 172/8.55, 175/8.70, 200/9.95 | 87/9.30, 100/10.65 |
| SEPARATE_RETREAT | 225/11.20 | 113/12.00 |
| WAIT | 233/11.60, then every 25 calls from 250 to 2400 | 118/12.50 |
| HOVER_CHECK on ID 5 → APPROACH | No further transitions | 124/13.10, 125/13.35, 131/14.05 |
| DESCEND → CLOSE → LIFT | — | 135/14.60, 142/15.50, 150/16.35, 154/16.80 |
| BASKET_HOVER → LOWER → RELEASE | — | 163/17.75, 175/19.00, 188/20.40, 200/21.80, 207/22.60 |

Both runs skipped carton 1. At calls 141 and 66 the images show that carton beside a tube and a third, fast incoming tube. V2 split the mixed silhouette into two tubes, losing the carton's skip status. Both descents stalled at 42 mm TCP height against a 27 mm goal and a 7 mm tolerance. Both retreated without a sweep. At retreat the incoming track prediction was +44 mm Offline and +175 mm Real-Time. Those are extrapolations during occlusion. From call 250 onward, only Offline call 575 shows tracks, already beyond reach. There is no saved Offline image after 141 to establish the exact contact outcome. A merged triple is a plausible failure mode tested synthetically. Real-Time call 124 shows a clear trailing 2. The aligned wrist strip reads 2 at 0.918 with margin 0.290 while unrestricted OCR favors the nearby 1.

### Return and separation failures

**Offline seed 3.** The first tube reached RETURN_OPEN at call 649. A different parcel, ID 5, was read as 4 at 0.962 by call 788. From call 830 the same 64 mm grasp persisted through **74 distinct RETURN_RAISE entries**. Each had a new track 5–43 mm from the hand at TCP height 109–126 mm. The tracker alternately called those fragments cartons (64) and tubes (10). Nine return-entry PNGs show the held carton while another carton crosses the belt and leaves. At calls 1900 and 2074 the detector finds no belt traffic, yet both descents still abort. The exact abort frames are absent. A synthetic projection of the held front edge at TCP height 120 mm reproduced the self-detection and abort in v2. Repeated re-grasping was not observed in this trace.

**Real-Time seed 4.** Call 52 reads 3 at 0.915 with margin 0.400. The trailing track is confirmed by call 57. The first lower lasts from 7.50 to 10.15 s. The 78.7 mm opening exceeds v2's 70 mm guard. The 39 mm TCP was still 12 mm above goal, and 2.65 s exceeded the shared 2.6 s limit. The second attempt *did* enter SWEEP at call 138, 1.45 s after lowering began. By call 150 the shared deadline had expired. The TCP moved 28 mm along the belt in 1.25 s, roughly the belt travel alone. The measured center gap at call 175 was still 57 mm. No close was issued.

### V3 control and replay checks

* State simulation time drives deadlines, close following, dwell and sweep travel. Legacy duration parameters retain their 20 Hz units, giving 0.60 s close, 0.50 s open and 0.80 s inspection by default. Duplicate state times reuse the command. Future, repeated and over-budget exposures cannot vote or refresh tracks. Aligned reads require an exposure after pose arrival. After retreat, pre-retreat images cannot establish clearance. The trace now records dt, image age, freshness, phase time and commanded sweep offset.
* Each undilated body supplies its own color and center. Connected pairs and triples require supported dark seams across perspective-normalized rows. Unresolved silhouettes remain obstacles. V3 measures carton / tube / tube at +157 / +94 / −498 mm on Offline call 141 and +159 / +94 / −491 mm on Real-Time call 66. Both tests retain the carton's prior skip. A connected synthetic triple only permits a sweep toward free space.
* The return filter projects the held front edge into the grazing camera and excludes shallow fragments near the hand. Prior tracks, nearby arrivals and unresolved obstacles still block release. The call 924 replay with simulated joint feedback reaches RETURN_OPEN → RETURN_RETREAT → WAIT once. At 64 mm measured width the release test keeps commanding open without registering a return. At 80 mm it registers one inspected skip, retained through 400 ms of missing detections with the existing shape and 32 mm association gates.
* The wrist seam read at call 57 now assigns 3 to the trailing body at 0.882 / 0.318 and abstains on both bodies at call 108. The open hand may start sweeping at 20–45 mm height with lateral and orientation checks. Lowering and sweep have separate 3.0 and 2.6 s limits with a 4.5 s total bound. The 50 mm command advances at 55 mm/s relative to the belt, limited by measured travel. The late-contact test reaches SWEEP at 2.65 s, then a stalled pad times out with only about 12 mm commanded. Compression to 65 mm or a high stall never triggers a sweep.
* Repeated call 57 imagery with distinct timestamps, 75 or 78.7 mm width, 39 mm contact height and 6 mm lateral deflection drives a measured sweep of at least 42 mm and a retreat. Only after synthetic feedback shows centers at −85 and +27 mm does the controller close on the trailing target. A pair that stays together never closes. The call 124 clear-tube test reaches DONE with 50 ms, 100 ms and irregular 50–250 ms callbacks, including 150 ms image delay. Each captured image supplies one independent sample. Simulated servo response, separation, grip retention and support in the basket require live validation.

### V3 verification

The suite passed **80 tests** with no skips. Ruff passed E9 and F. One intermediate timing run averaged 15.13 ms before optimization. Profiling showed repeated IK solves for a stationary goal. V3 caches that solution per WAIT visit, still rate-limits from measured joints, and uses fixed-size vector products inside IK. Three post-change timing runs of 420 calls each gave means **3.63, 3.67 and 3.68 ms**, p95 values 6.98, 6.99 and 7.09 ms. The test uses 11 previous development pairs plus all 10 complete v2 pairs, 20 calls per pair, excluding PNG decoding, HTTP and simulation. The assertion is on mean CPU `model_inference_s` below 15 ms. Timings vary with host load.

```sh
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 RUFF_NO_CACHE=true
/home/rocos/miniconda3/envs/franka-gpt/bin/pytest -q -p no:cacheprovider tests/test_v12_ruabench_live.py
/home/rocos/miniconda3/envs/franka-gpt/bin/pytest -q -p no:cacheprovider tests/test_v12_ruabench_live.py -s -k cpu_inference_budget
/home/rocos/miniconda3/envs/franka-gpt/bin/ruff check --select E9,F franka_rsi/rsi/v12_ruabench_live tests/test_v12_ruabench_live.py
```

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
