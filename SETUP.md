# The setup

How GEEKBAR is put together, how to run it, and what has been measured on it.

## What it does

One hand held in front of an iPhone drives a Franka Panda in robosuite's Lift, Can, Square and Tool Hang tasks.
Runs can be saved in robomimic's file layout, policies trained on them with robomimic's own trainer, and those
policies rolled out in the same simulator under the same arm controller.

```
iPhone, CamTeleop app (wide + ultrawide frames over USB)
  -> hand tracker: cam-teleop/track.py (WiLoR) -> camteleop_relay.py :8768
     or MediaPipe: camteleop_camera.py -> stereo_server.py :8775 -> viewer in the page (landmarks + stereo depth)
  -> page :8000 (calibrated hand pose -> gripper target, sent on every drawn frame)
  -> panda_server.py :8001 (arm controller every 2 ms, robosuite physics) -> recordings/panda-clean/<task>.hdf5 -> bc/
```

## Parts

| Part | Files | Runs in |
|---|---|---|
| Phone app, CamTeleop, and the WiLoR tracker | `cam-teleop/` (a copy of [matteopaz/cam-teleop](https://github.com/matteopaz/cam-teleop) at `60a90c4`, plus the refocus command) | the iPhone; `cam-teleop/.venv-track` |
| Tracker relay (WiLoR path) | `camteleop_relay.py`, `web/camteleop-pose.js` | `.venv`, 127.0.0.1:8768 |
| Camera adapter, receiver and viewer (MediaPipe path) | `camteleop_camera.py`, `stereo_server.py`, `web/stereo.html`, `stereo.js`, `tracker.js`, `stereo-worker.js`, `stereo-geometry.js` | `.venv-track` and `.venv`, 127.0.0.1:8775 |
| Page server | `server.py` | `.venv`, 127.0.0.1:8000 |
| The page: hand pose to gripper target | `web/panda.html`, `panda.js`, `stereo-hand-control.js`, `motion-calibration.js`, `stereo-hand-estimator.js`, `hand-pose.js`, `hand-position.js`, `hand-orientation.js`, `frames.js` | the browser |
| Simulator and arm controller | `panda_server.py`, `panda_sim.py`, `panda_control.py`, `demos.py` | `.venv-panda`, 127.0.0.1:8001 |
| Training and rollouts | `bc/` | `.venv-bc` |
| Checks against robomimic's data | `scripts/` (`demo_stats.py`, `compare_scenes.py`, `replay_check.py`, `reach_check.py`), `validation/` | `.venv-panda` |

Not in git: the three Python environments (`requirements.txt`, `requirements-panda.txt`, `requirements-bc.txt`
say what is in each), `node_modules/` (`npm ci`), `data/robomimic/` (robomimic's own demonstrations, 605 MB, from
Hugging Face `robomimic/robomimic_datasets`, `v1.5/<task>/<ph|mh>/low_dim_v15.hdf5`), `recordings/` (our runs),
`.runtime/` and `bc/out/`.

## Start it

Plug the phone in by cable and open CamTeleop (build it from `cam-teleop/CamTeleop.xcodeproj`; it sends over USB
only, with no address or token to enter). Then:

```sh
npm run hand:camteleop   # WiLoR tracker without its own rendering, and the relay
npm start
npm run panda            # PANDA_TASK=Can npm run panda starts on another task; the page's Task menu also switches
```

Open http://127.0.0.1:8000/panda.html in Chrome. The page has to come from port 8000: the simulator accepts a
page from that address only. A second simulator for another tab is
`PANDA_TASK=Can .venv-panda/bin/uvicorn panda_server:app --port 8003` with `panda.html?port=8003`.

`npm run hand:mediapipe` in place of `hand:camteleop` gives the MediaPipe tracker with our own stereo depth; the
panel's **Hand tracking** menu loads the matching page (`?tracker=mediapipe`). Each tracker keeps its own saved
calibration. The phone serves one reader over USB, so only one of the two can run, and `cam-teleop/viewer.py` or
`receive.py` must be stopped.

## Using the page

1. **iPhone** is the source (**Mouse** is for trying a task without the phone).
2. **Calibrate**: eight prompts, holding still at each: rest, forward, up, down, left, right, then two hand
   poses. The reaches teach the page your directions (so the phone may stand anywhere and lean) and how far you
   reach; the two poses give the tracker's readings for the two ends of the gripper's pitch. It is saved in the
   browser. If the two pose readings are less than 12 degrees apart the panel says so and the gripper stays as
   the tracker reads it: calibrate again.
3. **Enable control**. Your hand at its rest point is the arm at its start pose, and each of your reaches is the
   arm's full range that way.
4. **Space** closes the gripper, and opens it again; the **Gripper** button switches to a thumb-index pinch.
   **Esc** pauses.
5. **Refocus** makes the phone focus once on the centre of its picture and hold that focus (until then it
   refocuses by itself). The page server sends the command over USB to the app's control port, 49174.
6. When the task's own check passes, the panel shows the time. **Save run** writes the run; nothing is written
   otherwise. **Reset scene** starts the next episode.

## How the hand drives the arm

- **Position** is absolute. The rest point of the calibration is the arm's start pose. Each direction has its own
  gain, the arm's range that way from this episode's start divided by your reach that way (limited to 0.3 to 8),
  worked out again at every episode start. The Spatial gain slider multiplies it (1.0 after a calibration).
- **Orientation**: the gripper's fingers point where your fingers point. Fingers down is the gripper straight
  down; turning your forearm spins the gripper, which is the arm's last joint. The turn about your fingers is
  eased over 0.25 s.
- **Pitch** (how far the gripper leans from straight down; the default since 2026-12-02, `PITCH_SMOOTH` in
  `web/panda.js`). The tracker's reading of the fingers' lean is stretched between the two calibrated poses:
  the fingers-down reading is 0 degrees, the flat-hand reading is 90, and anything past flat stays at 90, so
  the gripper is never asked to point above level. The result is eased with a 0.6 s time constant
  (`?pitch=<seconds>` in the page address sets another) and held while the hand is not tracked. The whole range
  can be reached, but 0, 45 and 90 degrees are favoured: near each of them the gripper's lean changes a fifth
  as fast as the hand's (`PITCH_FAVOUR`), and faster in between. The direction of the lean, the turn and the
  heading still come from the hand. The simulator's cap on the lean is 90 degrees on our controller
  (`MAX_TILT_OURS` in `panda_sim.py`; 45 until then).
  `?pitch=off` gives the page as it was before: the tracker's rotation used as read, six prompts in the
  calibration, and its own saved calibration (the two modes do not share one). The simulator's cap stays at 90
  either way.
- **How far the arm can follow a lean** (simulator sweep, 2026-12-02: position held, lean asked 0 to 90 degrees
  over 2 s, at the start and four other places, Lift and Can; the script was a scratch one and is not in the
  repo). Tipping the fingertips back toward the base the gripper reached 82 to 83 degrees everywhere from
  robosuite's start. Tipping them forward, away from the base, it reached only 34 to 67 degrees with the
  position kept within 1.6 cm; the wrist runs out. From the old tucked start, which is what the mode was tried
  by hand with, forward reached 36 to 73 degrees in most places with the position kept, and 85 degrees at the
  Lift start by letting the gripper slide 9.5 cm. So a flat hand does not always give a level gripper.
- **Tracking**: see "The two hand trackers". The arm stops if no pose arrives for 0.25 s.
- **Gripper**: the space bar by default. The pinch (closes when the thumb-index gap is under 0.45 of the knuckle
  line, opens over 0.76) is switched on with the Gripper button; on the MediaPipe tracker it opened and closed by
  itself while the hand moved.

## The arm controller (`panda_control.py`)

Runs on every 2 ms physics step in place of robosuite's own controller; the page's target is read 50 times a
second. A Cartesian position and orientation law with the target's own velocity fed forward gives a gripper
velocity (at most 0.9 m/s and 5 rad/s); damped least-squares inverse kinematics turns it into joint speeds (within
the real Panda's joint speed limits), with the last joint cheap so a hand turn spins the gripper and not the arm,
the spare freedom pulling back to the start posture, and position kept ahead of orientation when a joint is on
its stop; a joint velocity servo with gravity compensation drives the motors within their torque limits.

The target the controller is given is first kept inside a box over the table, within reach of the wrist, and
within the lean limit; close to the base the gripper is tipped back so it can reach the near edge.

Measured on 2026-11-28, before later tuning: a 5 cm step 90% done in 160 ms, 10 cm in 220 ms, overshoot up to
5%; a target moving at 30 cm/s followed 14 ms behind.

## Tasks and start poses

robosuite 1.5.2 environments built by its own classes, so scenes are the ones robomimic's demonstrations were
recorded in: `Lift`, `PickPlaceCan`, `NutAssemblySquare`, `ToolHang`, and `Blocks` (free play, not scored).
Objects are placed at random as robosuite does.

Since 2026-12-02 (after the demonstrations below were recorded) an episode of Lift, Can, Square and Tool Hang
starts where robomimic's demonstrations start: robosuite's own start joints (0, 0.196, 0, -2.618, 0, 2.942,
0.785) with its own start noise (0.02 rad a joint, drawn anew every episode), which puts the grip point 21 cm
above the table (19 cm on Square) over its middle, leaning 7 degrees, fingers half open. Measured with the noise
switched off, the joints and the grip point equal a plain `robosuite.make` reset exactly on all four; with it on,
100 episodes average within 0.006 rad and 0.7 cm of the first states of robomimic's expert demonstrations.
Choosing "Expert demo" or "Mixed demo" in the panel starts an episode from the exact first state of one of
robomimic's demonstrations, as before.

The tucked start (`START_QPOS` in `panda_sim.py`: arm back, gripper straight down 10 cm above the table, 14 cm
nearer the base) is what all 41 Lift and 150 Can runs began from. It is still in the code: `tucked=True` on a
task's entry in `TASKS` uses it, and Blocks, which robomimic does not have, keeps it. Training sets made from the
old runs still work: rollouts and replays take the start pose from the runs themselves (`common.match_start`).
`bc:prepare` keeps only the runs that begin from the pose most runs in a file begin from, so new runs saved into
a file that already holds tucked ones are left out until they are the majority: move the old file aside first.

## What a saved run holds

`recordings/panda-clean/<task>.hdf5` (the first set is in `recordings/panda/`), robomimic's layout, one group
per run, one row per 50 Hz tick from the first command to four ticks after the task's check first passes:

- `states`: the full simulator state, and `model_file`: the scene, so a run can be started again exactly;
- `actions`: the target the controller was following: position, rotation vector, gripper (-1 open, +1 closed);
- `obs/*`: robomimic's state observations (gripper position and orientation, finger positions, joints, object);
- `rewards`, `dones`, and the attributes `success`, `seconds`, `source`, `controller`, `control_hz`, `saved_at`.

No camera images are saved.

## The two hand trackers

Both feed the same calibration, mapping, controller and recorder.

- **WiLoR (default).** `cam-teleop/track.py` fits a hand model on the wide lens and aligns it with a stereo
  point cloud. `camteleop_relay.py` passes its 21 joints, palm centre and orientation to the page for each frame.
  Right hand only. Poses are used until 280 ms old (`&maxage=`). Measured live: about 13 poses a second, each
  about 130 ms old on arrival (54 ms to decoded pictures, 77 ms of tracking).
- **MediaPipe.** `camteleop_camera.py` decodes CamTeleop's H.264 pairs and hands the viewer the wide lens at
  832 x 468 and the centre 832 x 468 of the ultrawide; the viewer finds landmarks with MediaPipe and measures
  depth by matching patches between the lenses. Depth is held for 2 s when it drops out; a pose older than
  180 ms is not used. CamTeleop leaves lens-distortion correction off and does not lock focus, which this viewer
  was not tuned for; the effect is not measured.

All demonstrations below were recorded with the MediaPipe tracker: the first set through our earlier phone app,
Stereo Bridge (removed; tag `demo-setup-2026-12-02`), and the second set before the WiLoR tracker was connected.

## Training and rolling out policies (`bc/`)

robomimic cannot roll these runs out itself: their actions are targets for our controller at 50 Hz, not its
own 20 Hz delta commands. So training is robomimic's, and rollouts are done here.

```sh
npm run bc:prepare -- lift-nico recordings/panda/lift.hdf5 [--take N]
npm run bc:replay  -- lift-nico              # does the simulator do again what was recorded?
npm run bc:train   -- lift-nico --algo bc    # or --algo bc_rnn
npm run bc:rollout -- lift-nico/bc-s1        # every checkpoint, 50 episodes each
```

- **prepare** copies the recording and reads the copy (opening the file while the simulator is saving to it makes
  the save fail), keeps successful runs that start from the usual arm pose, and writes
  `bc/out/<set>/data.hdf5` with a 90/10 split. The action is the step from the gripper to the recorded target, in
  robomimic's units (1 is 5 cm or 0.5 rad), not cut at 1: cut, only 4 of 12 Lift runs still succeeded on replay.
- **train** calls robomimic's `train()` with the configuration its `generate_paper_configs.py` makes for state
  input on human data. `bc`: MLP 1024 x 1024 with a 5-mode mixture output. `bc_rnn`: LSTM 2 x 400 over 10 steps,
  mixture output. Both: learning rate 1e-4, batch 100, 2000 epochs of 100 steps, inputs gripper position,
  gripper orientation, finger positions and the object observation. Changed: the data file, no rollouts inside
  training, a checkpoint every 50 epochs. robomimic's import of a language model it does not use for this is
  skipped (`common.skip_language_model`); the model is not on this machine.
- **rollout** runs each checkpoint in the same `PandaSim` and controller that recorded the runs, from the same
  start pose with the task's random placement, the same 50 start states for every checkpoint, success by the
  task's own check. It takes a second look at the scene before the first action, because robosuite reports the
  object's pose relative to the gripper as zeros on its first look after a reset.
- **replay** starts runs from their own first state and drives them again with the recorded targets and with the
  training actions.

## Measured on 2026-12-02

Two sets of runs. The first (`recordings/panda/`) started from the tucked pose 10 cm above the table with a 45
degree lean cap; the second (`recordings/panda-clean/`) started from robosuite's pose with the calibrated pitch.

Saved runs (all successes; attempts that were not saved are not counted), time from first command to success:

| Task | Runs | Mean | Median | Shortest to longest | robomimic expert | robomimic mixed |
|---|---|---|---|---|---|---|
| Lift, first set | 41 | 3.6 s | 3.5 s | 2.3 to 6.8 s | 2.2 s (200 demos) | 5.0 s (300) |
| Lift, second set | 52 (65 recorded, 15 removed; 50 trained on) | 4.8 s | 4.6 s | 2.6 to 8.8 s | | |
| Can, first set | 150 | 5.6 s | 5.5 s | 3.7 to 11.5 s | 5.6 s (200) | 10.3 s (300) |
| Can, second set | 99 | 6.6 s | 6.5 s | 4.0 to 11.1 s | | |
| Square | 3 | 21.3 s | 14.2 s | 12.6 to 37.1 s | 7.3 s (200) | 13.3 s (300) |

Their runs start from a different arm pose and use robosuite's controller, so the times are not like for like.

Replay: Lift reproduces every joint and object coordinate within 0.0001; Can succeeds 8 of 8 with the gripper
within 0.3 cm of the recording.

Policies, the robomimic paper's BC network, 50 rollouts per checkpoint, one seed each. Mean is over
checkpoints from epoch 600. Our sets and robomimic's own simulator were rolled out every 50 epochs (40
checkpoints), robomimic's paths every 200 (10 checkpoints).

| Demonstrations | Simulator and controller | Best checkpoint | Last | Mean |
|---|---|---|---|---|
| Lift, first set, 41 runs | ours | 56% (epoch 600) | 32% | 32% |
| Lift, second set, 50 runs | ours | 52% (epoch 1100) | 28% | 39% |
| Lift, 41 of robomimic's paths done again by our controller | ours | 72% (epoch 400) | 60% | 58% |
| Lift, robomimic's own 40-demo subset | robomimic's | 90% (epoch 500) | 70% | 76% |
| Can, first set, 150 runs | ours | 50% (epoch 800) | 20% | 25% |
| Can, second set, 99 runs | ours | 24% (epoch 1100) | 18% | 11% |
| Can, 150 of robomimic's paths done again by our controller | ours | 22% (epoch 1400) | 14% | 17% |

The best checkpoint is how the robomimic paper reports, and is the best of many noisy measurements (a 50-episode
rate is good to about 14 points either way). For Can the paper gives 95% for this network on 200 of its own
demonstrations in its own simulator; that was not re-run here.

## Why the policies fall short (study of 2026-12-02)

Scripts: `bc/study/`. Every number below is measured from recorded simulator states, the same way for our runs
and robomimic's.

**How the runs were done.** Median over runs; "theirs" is robomimic's expert set.

| At the grasp | Lift, ours | Lift, theirs | Can, ours | Can, theirs |
|---|---|---|---|---|
| Gripper lean from straight down | 45 deg (the simulator's cap) | 7 deg | 45 deg (the cap) | 6 deg |
| Final approach, angle above level | 27 deg | 76 deg | 63 deg | 68 deg |
| Grip point off the object's centre, sideways | 1.6 cm | 0.8 cm | 1.5 cm | 0.7 cm |
| Gripper speed when it closes | 7 cm/s | 9 cm/s | 8.5 cm/s | 4 cm/s |
| Top speed | 55 cm/s | 24 cm/s | 87 cm/s | 38 cm/s |
| Gripper path | 48 cm | 27 cm | 161 cm | 109 cm |
| Time to success | 3.5 s | 2.2 s | 5.5 s | 5.5 s |

On Can both carry the can about 29 cm above the bin floor and let go with its underside about 19 cm up: going
over the bin and dropping is what robomimic's expert does. Theirs lets go at the edge of the can's compartment
while still moving at 27 cm/s (the can's centre is 0.2 cm from the edge, often outside it); ours lets go 5.7 cm
inside it.

**How much error each way forgives.** Recorded runs replayed with every target moved by one fixed offset in a
random direction (`fragile.py`), share that still succeed:

| Offset | Lift, ours | Lift, their paths | Can, ours | Can, their paths |
|---|---|---|---|---|
| 0.5 cm | 82% | 100% | 85% | 100% |
| 1 cm | 71% | 96% | 82% | 93% |
| 2 cm | 48% | 83% | 50% | 68% |
| 3 cm | 30% | 41% | 35% | 28% |

Within our own runs the ones that closed with the grip point within about 1 cm of the object's centre forgave
the most (Lift 79% against 50% for those over 2 cm off; Can 72% against 54%).

**What the trained policies do wrong** (40 episodes each, `why_fail.py`, `why_fail_can.py`):

- Lift, ours, last checkpoint: 17 close with the cube more than 2 cm from the grip point, 7 push the cube away
  before closing, 3 close on it and do not raise it, 3 never close, 10 succeed.
- Can, ours, last checkpoint: 23 close without getting the can off the floor, 11 succeed; of the 13 episodes that
  carried the can, 11 placed it. The grasp fails, not the drop.
- Can, robomimic's paths: 14 miss the grasp, and of the 25 that carried the can only 9 placed it (10 let go over
  the second bin outside the compartment, 4 before reaching it). Their let-go-at-the-edge release is the hard
  part to copy; ours is the easier one.

**What this says.**

1. The way the runs were done costs about 25 points on Lift (58% to 33% typical, same simulator, controller and
   harness). The low start pose makes the Lift approach shallow and sideways: a 1 cm error spoils 29% of our runs
   and 4% of robomimic's, which come straight down. The gripper's 45 degree lean was suspected as well and is
   cleared ("The lean cap" below).
2. The setup costs about as much again on Lift (77% to 58% with the same paths), and is the larger part on Can,
   where even robomimic's paths reach only about 17% here. The cause is not found. Ruled out by rollouts of the
   same checkpoints: steadying the gripper command over 5 ticks; driving the fingers by robosuite's rule; always
   taking the most likely branch of the policy's mixture. Ruled out by retraining: writing the action as the
   target itself instead of the step toward it (Lift, their paths: 33% typical against 58%; ours: 1%).
   Not tried: BC-RNN, a slower tick rate for the policy, more than one seed.

**Demonstrating for a policy.** From the table of how robomimic's expert does it and from which of our own runs
forgave error:

- Start high. From robosuite's start (21 cm above the table) the straight line to the object comes down at about
  60 degrees; from the tucked start (10 cm) it is 18 degrees. The benchmark tasks now start from robosuite's
  start ("Tasks and start poses").
- Come over the object first: be 6 to 14 cm above it by the time you are within 3 cm sideways, then go straight
  down.
- Leave the gripper's lean alone. An earlier version of this list asked for a vertical gripper; the check under
  "The lean cap" below found that the lean costs nothing.
- Centre the grip point within 1 cm before closing, and be nearly still when you close (under 5 cm/s on Can).
- Half the speed: 25 cm/s on Lift and 40 cm/s on Can at most, and the shortest path.
- Can: keep letting go well inside the compartment, as now.

**The lean cap (checked 2026-12-02, after the study).** This describes the setup the demonstrations were
recorded with: a 45 degree cap and no pitch calibration. Later the same day the user tried the calibrated,
smoothed pitch with the cap at 90 and kept it ("How the hand drives the arm"), so "the cap is 45" below is no
longer the code; the replay result itself stands. The gripper points where the fingers point, and the
simulator stops its lean from straight down at 45 degrees on our controller (`MAX_TILT_OURS` in `panda_sim.py`;
30 on robomimic's controller, 80 on Tool Hang). A hand held in front of the phone reads 58 to 131 degrees from
straight down (measured 2026-12-01), so it is past the cap nearly all the time and the gripper sits at a steady
45 degrees, leaning toward the side the fingers point. With the cap lifted (2026-12-01, 23:45) the commanded
lean ran from 0 to 160 degrees and jumped by up to 50 degrees between ticks, which the arm could not follow.
In the demonstrations the commanded lean was at the cap when the gripper closed in 40 of 41 Lift runs and in all
150 Can runs. The fingers open across the lean, so the two fingertips stay at nearly one height (1 cm apart,
median).

Does the lean make a grasp less forgiving? Lift runs replayed with the lean swapped and the grip point's path
kept (`bc/study/lean_test.py`, 41 runs, 4 shifts each; share that still succeed):

| Paths | Gripper | No shift | 0.5 cm | 1 cm | 2 cm | 3 cm |
|---|---|---|---|---|---|---|
| robomimic's | as recorded, 7 deg | 100% | 100% | 96% | 83% | 41% |
| robomimic's | leaned 45 deg (41 reached) | 100% | 100% | 98% | 82% | 57% |
| ours | as recorded, 45 deg | 100% | 82% | 71% | 48% | 30% |
| ours | upright | 71% | 73% | 73% | 45% | 32% |

No: robomimic's paths forgive as much with a leaning gripper, and ours do not improve with an upright one. What
makes our runs fragile is the path, not the lean. Checked on Lift by replay only: not on Can, and no policy was
trained on leaned or upright runs.

## Tests

`npm test` (page server, receiver, the CamTeleop camera adapter, the tracker relay and pose conversion, hand
maths), `npm run test:panda` (simulator and controller), `npm run test:bc` (action encoding).

## Not checked

- The calibrated pitch was tried by hand from the old tucked start only. Together with robosuite's start, which
  is now the default, it has not been driven by hand, and no run has been recorded with it.
- No demonstration set has been recorded, and no policy trained, with the WiLoR tracker.
- Since the Stereo Bridge app was removed and the tracker moved into this repo (2026-12-13) the tests pass and
  the app compiles; the page has not been driven by hand, and Refocus has not been tried on a phone.
- BC-RNN has not been trained. More than one seed has not been run.
- No run has been recorded in the recommended way, so the gain from it is not measured.
- Rollouts of runs recorded under another controller (Matteo's) work on scripted runs only.
