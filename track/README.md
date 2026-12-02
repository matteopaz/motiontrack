# Hand tracking with the phone's depth camera

A second take on tracking, kept apart from the older pipeline in `web/`. The phone's front depth camera gives a
distance for every pixel, the landmark detector says where the 21 hand joints are in the picture, and a jointed
model of the operator's own hand is fitted to both. The result is the palm's position and full rotation plus the
finger angles, in every view of the hand, including ones where the palm is hidden.

## Run

```sh
npm run track          # bridge on http://127.0.0.1:8010 (needs .runtime/stereo-token and .venv)
npm run test:track     # the page's logic (node)
npm run test:arm       # the arm controller in the simulator (needs .venv-panda)
```

In a git worktree the virtualenvs and `.runtime` are not there: link them from the main checkout
(`ln -s ../motiontrack/.venv ../motiontrack/.venv-panda ../motiontrack/.runtime .`) or call the main checkout's
interpreters by path, as was done while this was written.

1. Plug the iPhone into the Mac, unlock it and open Stereo Bridge. The bridge switches the app to its front
   depth camera over USB (the rear-camera mode is still the app's default for the older pipeline).
2. Put the phone where its screen faces your hand, 25 to 45 cm from it. Lying flat on the desk under your hand
   is best for palm-down work; standing in front of you also works.
3. Open the page. Hold your open hand flat toward the phone for a second so it can measure your hand. Then point
   your flat hand straight ahead and press **F** to set which way is forward. **R** recentres the model hand.
4. **Run pose test** steps through twelve poses; hold each and press **Space** to measure it. The run is saved
   in `recordings/track/<time>/`.

Only one program can read the phone at a time: stop `scripts/stereo_usb.py` (the older relay) while this runs.
With both running they knock each other off every second or so and frames arrive in bursts with 1.2 s holes
(measured 2026-12-01; it looks like heavy lag).

The phone app must be this branch's build: only it knows the request for the front depth camera. A build from
another branch has the same bundle id, so installing it replaces this one; the bridge then reports "The phone
disconnected." over and over (that build closes the connection when asked for depth) while the older server on
port 8765 keeps receiving rear-camera frames. Install this branch's build again to come back.

## Driving the arm

```sh
npm run track:sim      # the Panda sim with our controller on ws://127.0.0.1:8012 (needs .venv-panda)
```

Page: `http://127.0.0.1:8010/robot.html`. **E** starts and pauses, **Space** closes and opens the gripper (so does
a thumb-index pinch), **R** resets the scene, **C** calibrates the range, **F** sets forward.

- `web/mapping.js`: hand to gripper. Everything is relative to the moment control starts (it starts once the hand
  has been still for 0.2 s): the hand as it is then stands for the gripper as it is then. The palm's position
  moves the grip point (gain 2, or per-axis gains from a calibrated range). The hand's turns are replayed on the
  gripper through the shortest re-aiming of the fingers' direction onto the gripper's, so a forearm roll is a spin
  about the gripper's own axis, a wrist bend is a pitch, a sideways swing swings the tip. The hand's orientation
  is taken with 3 degrees of slack so the arm does not chase the tracker's wobble. The lean from straight down
  is scaled by the page's Lean setting (1 = all of it, 0 = the gripper only spins) and capped at 55 degrees. The
  jaws are wide open unless the hand pinches or Space holds them shut. While the gripper closes or opens the pose
  is held from 100 ms before to 330 ms after, and control carries on from the held pose (grasp stabilisation
  after Chen et al., ICRA 2026).
- `arm.py`: the arm. A QP at 100 Hz turns the pose into joint velocities, position first, orientation in the
  freedom the position leaves, with joint angle, speed and acceleration limits as hard constraints; a
  computed-torque joint servo follows it at every physics step. Three things keep it from winding up: the spin
  about the gripper's axis is the last joint's alone and is dropped at its stop; the forearm roll is kept within
  1.4 rad so the wrist cannot go round its singularity (the start pose is 11 degrees from it); and freedom nothing
  else uses drifts back to the start posture at 1.5 /s. It also cancels the simulator's air drag on the arm's
  joints (`still_air`), which otherwise caps the gripper's spin at 71 degrees a second: a change to the
  benchmark's physics.
- `sim.py`: robosuite's tasks with that controller, served to the page.

Measured in the sim (2026-12-01): 5 to 15 cm steps reach 90% in 0.12 to 0.32 s without overshoot; a 90 degree
spin takes 0.7 s on the last joint alone; after 36 s of sweeps, 40 wild hand moves and tracker flips fed through
the page's own mapping the arm returns to its start within 0.0 mm, 0.0 degrees and 7 degrees per joint (before
the three measures above, joints were left up to 145 degrees away). From the start pose the last joint has 121
degrees of travel one way, so a palm-down to palm-up roll ends about 30 degrees short.

## How the pose is found

- `web/pose.js` `observe`: each landmark becomes a line of sight and the measured distance to the skin along it.
- `web/hand-model.js`: the hand as a rigid palm and jointed fingers, sized from an open-hand view of the operator,
  with skin modelled as balls around the joints and along the bones.
- `web/hand-fit.js`: moves the palm and bends the fingers until every joint lies on its line of sight and, along
  every line of sight, the model's first skin is at the measured distance. A hidden joint therefore still helps:
  its line of sight ends on whatever part of the model covers it. Each frame starts from the last fit; other
  starting orientations are tried every few frames and whenever the fit is poor.
- `web/hand-tracker.js`: the whole pipeline for one frame, shared by the page and the offline replay. Gravity from
  the phone gives up; the world frame is x away from the operator, y to their left, z up. A turn no hand could
  make between two frames is held back until it persists.
- Roll, pitch and yaw are zero for a flat hand, palm down, fingers pointing away from the operator.

## Tools

```sh
node track/replay.mjs [NAME] [--frames] [--fits fits.json]     # run the tracking again on a recording
python track/report.py [NAME]                                  # numbers from a recorded pose test
.venv-bc/bin/python track/inspect_frames.py live out.png       # one live frame: colour beside depth
.venv-bc/bin/python track/inspect_frames.py session NAME --fits fits.json --only 100 460   # fitted hand over frames
REPLAY=recordings/track/NAME/packets.bin .venv/bin/uvicorn bridge:app --app-dir track --port 8011 --ws-per-message-deflate false
```

## What has and has not been checked (2026-12-01)

- Unit tests: a synthetic hand turned through every view with open, fist and pinch fingers, up to 20 of 21 joints
  hidden, detector noise 3 mm and depth noise 2 mm: median orientation error under 5 degrees, 95% under 13.
- One real recording (phone standing, hand 47 to 73 cm away, 1661 frames): pose believed in 93% of frames against
  55% for the first version of this branch; fist, thumbs-up and a flat hand pointing at the camera are placed.
- Not yet checked: a live run with the phone lying flat at 25 to 45 cm; the left hand on a real hand; the pinch
  thresholds on a real hand.
- The arm page with a real hand: the first two versions were tried live and judged "not good" (absolute
  orientation, then relative with the gripper pivoting about its wrist): the wrist joints sat on their stops for
  half the time and the target jumped up to 65 cm in half a second. The third (relative, pivot at the grip point,
  lean cap, no wind-up) was driven live for 45 s on 2026-12-02 about 00:10: the last joint was no longer pinned,
  the grip point trailed by about 80 ms, but the gripper's orientation was still a median 18 degrees off. Causes
  measured in that run: the hand's orientation turned a median 2.2 degrees every frame (tracker wobble; the 3
  degree slack was added after), the hand asked for a median 42 degree lean from its starting pose (hence the
  Lean setting), and leans to the right or forward-right ran the forearm roll into its 1.4 rad bound (28 to 44
  degrees off there). The slack, the Lean setting and the open-unless-pinched jaws have not been tried live.
- Known weak spot: at 60 cm and beyond the detector sometimes swaps the fingers of an edge-on hand (it then also
  calls a right hand "Left"). The tracker holds the last pose through that for up to 4 seconds.
