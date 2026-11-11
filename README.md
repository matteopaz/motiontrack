# Motiontrack

Local webcam teleoperation of a MuJoCo KUKA iiwa 14, with a split camera / physics view. No images are sent to a server: MediaPipe runs in a browser worker with GPU inference and CPU fallback, and hand poses, raw tracking landmarks, video recording chunks, and control telemetry go only to the loopback process and local disk.

## Run

Requires Python 3.14 and Node (tested with Node 26 on Apple Silicon macOS).

```sh
git clone --recurse-submodules https://github.com/matteopaz/motiontrack.git
cd motiontrack
python3 -m venv .venv
.venv/bin/pip install -r requirements-lock.txt
npm ci
python3 scripts/model.py
npm start
```

Open http://127.0.0.1:8000 in a browser with WebGL, webcam access, and `requestVideoFrameCallback`. All runtime assets are served locally, including the hand model and WASM. The checkout already contains the downloaded model. To restore robot source, clone `https://github.com/google-deepmind/mujoco_menagerie` into `vendor/menagerie` and check out `f3b6013629c7b94f8ee93fd977b161fa8350f9bc` (only `kuka_iiwa_14` is needed).

1. Start camera. Face it with one hand visible, initially palm toward the camera.
2. Hold **Space**. Your first tracked hand position sets the center. Sweep your comfortable reach in all three dimensions, then release. Calibration needs at least 4 cm of estimated travel.
3. Select **Enable control**. The keydown position maps to workspace center `(0.35, 0, 0.60)` m. Your calibrated edge maps to 95% of the iiwa’s solved position reach along each ray. Pushing toward the laptop moves the robot forward; moving your hand to your right moves the robot right. The gripper is binary: an open palm opens the jaws, a fist closes them (see **Gripper** below). The normal pointing out of your palm sets tool +Z (from the gripper base along its parallel fingers): palm down points the gripper down. Wrist-to-middle-finger direction sets tool +Y and the remaining axis sets jaw opening. Both anatomical hands use this convention; only the displayed video is mirrored.
4. **Esc**, Stop, camera off, window blur, or tab hiding pauses control. Tracking missing for 200 ms commands zero arm velocity and preserves the jaw setpoint. Hold Space again to recalibrate; motion pauses during calibration. Simulation has no real robot transport.

## Interface

Two edge-to-edge panes: mirrored camera with skeleton/bounding box overlay, and MuJoCo simulation. Controls, calibration status, gripper state and timing stats live in the top-right monospace HUD. Press **H** (or the hide/HUD buttons) to hide the HUD and the pane help/legend overlays; the choice is remembered per browser. There are no header, cards, or separate control panels. The default simulation camera represents your eye position with the robot ahead and to your right: behind the base (−X), slightly on its left (+Y), and above it (+Z). Robot +X points away from you, +Y to your left, and +Z up; orbit dragging remains available.

The sim overlays the geometric position error (TCP → target, in meters), a chained P (red), I (green), D (blue) velocity sum, feedforward F (cyan), and the clipped net velocity command (yellow, from TCP). Velocity vectors use 0.25 meters of display length per m/s. HUD values are vector magnitudes in m/s. These are actual controller terms from the simulation, zeroed when control pauses or tracking times out.

## Control

MuJoCo runs a 5 ms timestep. A Cartesian PID (P=60, I=0.25, D=0.8 on filtered measured velocity, bounded integral and velocity) compares the calibrated target with actual TCP FK. Mink solves regularized differential IK with DAQP, arm-only joint bounds and a 1.5 rad/s velocity cap. Bounds brake toward a 0.03 rad joint-stop margin and permit bounded inward recovery after physical overshoot; they do not demand an impossible full correction in one 5 ms step. The gripper DOFs are frozen in arm IK and controlled separately. Limit braking takes priority over the acceleration comfort ramp. If DAQP has a numerical failure, the same regularized objective is solved with SciPy bounded least squares; if both solvers fail, a bounded hold/recovery command is issued and the next tick retries, without latching control off. The HUD reports solver mode and retry count. Arm velocity actuators (velocity gain 600) receive differential-IK joint velocities directly, with 40 rad/s² command acceleration limits and bias-force compensation. Orientation is also commanded as a bounded incremental twist (25/s gain with filtered angular-velocity feedforward, 2.5 rad/s cap), so a wrist turn does not overwhelm the position task. Cartesian FK is refreshed after every physics step. The server schedules against absolute deadlines to avoid cumulative real-time drift, and the HUD reports measured servo Hz. Hand position/orientation use speed-adaptive One Euro-style filters with motion-coherence gating, a 1 mm resting position band and a 0.25° resting rotation band. Coherent target velocity feeds forward into the actual velocity servo; noisy alternating motion does not. The jaw command is binary (see **Gripper**). Each jaw has its own position servo fed the same setpoint; there is no equality coupling (it caused the jaws to drift apart, see below). The output envelope is generated by Mink continuation from the workspace center, constrained by the actual joint limits, a base-column exclusion, and a floor at the scene's table top (rays that hit the table are refined to the exact plane). A geodesic surface interpolates the solved directional radii. Along each ray, input fraction `s=r/r_cal` maps to output fraction `0.95*s` inside calibration; outside it maps to `0.95 + 0.05*(1-exp(-19*(s-1)))`. Gain decays smoothly and the target never exceeds the computed ray boundary. The HUD displays input percentage and the current ray limit; the thin wireframe shows the 95% envelope.

Three.js renders MuJoCo's compiled mesh vertices and world geom transforms. It does not run a separate arm kinematic model. The arm model is MuJoCo Menagerie’s iiwa 14; its BSD license is in `models/KUKA-LICENSE`.

## Gripper

The browser computes a finger-extension score per frame (0 = fist, 1 = flat hand) from the PIP-joint bend of the four fingers. The server (`filtering.GripperFilter`) turns it into **open or closed**, nothing in between:

- **Hysteresis.** It closes below 0.35 and opens above 0.65. A half-curled or noisy hand keeps the current state.
- **Confirmation.** A new state must appear on 2 consecutive camera frames, so one mis-tracked frame cannot drop a held block. This costs one frame (33 ms at 30 fps).
- **Hold on loss.** When tracking is lost, control pauses, or calibration runs, the jaw state is kept.
- The jaw setpoint moves to its endpoint at 1 m/s, which is a 25 ms stroke.

`scripts/tracking_benchmark.py` measures about 167 ms (close) and 132 ms (open) from the first fist/open-palm camera frame to 90% jaw travel on screen. That includes the confirmation frame and the modeled 29 ms processing and 21.7 ms render allowances. The HUD's G lag shows only command → rendered jaws.

**Fixed jaw instability.** In the earlier model, any brisk arm motion pushed the jaws far outside their 25 mm stroke, by up to 36 cm. There were two causes:
- The joint-equality coupling between the jaws was a soft constraint fighting the two servos.
- The iiwa wrist had no motor armature behind its kv=600 velocity servos.

The coupling is removed, and every arm joint now has a 0.1 kg·m² armature. Jaw error during hard moves is now ≤ 2.6 mm. TCP tracking delay and step settling are unchanged.

## Scene: table and block

`scripts/model.py` adds:
- a 0.6 × 0.9 m table with its top at z = 0.20 m;
- a 35 mm, 50 g free-floating cube at (0.50, 0, table top), with high friction and torsional friction.

The open jaws give 12.5 mm of clearance per side, and the ~5 N per-jaw squeeze holds the cube with a large margin. The table top is the floor of the reach envelope. The TCP can go at most 5 mm below it (the fingertips stay 5 mm above the surface), so the arm cannot be commanded into the table. Grasp height therefore sits at the calibrated edge of your downward reach: push slightly past it and the fingers settle just above the table. **Reset block** in the HUD puts the cube back. Gravity compensation applies to the robot DOFs only. `tests/test_gripper_block.py` runs a scripted grasp → lift → release.

Joint/DOF layout: `qpos[0:7]` arm, `qpos[7:9]` jaws, `qpos[9:16]` block (xyz + wxyz); `ctrl[0:7]` arm velocities, `ctrl[7:9]` jaw positions.

## Measurement and limitations

```sh
npm test
.venv/bin/python scripts/benchmark.py
```

The UI reports inference duration, control solve + physics duration, actual video frame callback rate, and browser frame callback → first state acknowledging that input. The latter includes inference, transport, and state publication, but excludes sensor exposure/capture buffering and display scanout. These are distinct from physical end-to-end latency.

**Acceptance update (2026-10-28): the user accepted the available camera rate and requested measured latency; the original <10 ms / >100 camera fps target is not established.** Most laptop cameras deliver 30 or 60 fps. Requesting 120 fps cannot override hardware. A 200 Hz physics timestep is not a measured 200 Hz webcam loop; event-loop scheduling can also reduce real-time update rate. Benchmark results are recorded in VALIDATION.md.

Monocular translation fits the perspective projections of MediaPipe’s metric palm landmarks using an approximate focal length (0.9 image widths). Palm rotation is accounted for rather than treating foreshortening as a depth change. Scale, depth, occlusion, and foreshortening errors remain; this is not metric 3D reconstruction. MediaPipe's world landmarks are hand-relative, so they provide orientation rather than global translation. Palm orientation is less reliable for a fist or edge-on hand. The fist estimate uses finger extension rather than a trained gesture classifier.

The user accepted an unspecified parallel gripper (2026-10-28). The model is a generic parallel gripper with 50 mm total commanded travel, approximate dimensions and mass, not a validated Festo digital twin. The computed outer envelope is position-only: wrist orientation, self-contact, and obstacles can reduce achievable reach. It is not a guarantee that every orientation is feasible at every boundary point. Joint limits are enforced, but collision avoidance is not part of the IK solve. MuJoCo contacts remain enabled. These approximations need resolving before any hardware work.

## Upstream projects

- [MuJoCo Menagerie iiwa 14](https://github.com/google-deepmind/mujoco_menagerie/tree/main/kuka_iiwa_14)
- [Mink differential IK](https://kevinzakka.github.io/mink/)
- [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/web_js)
- [Three.js](https://threejs.org/)

`GOAL.md` is the original specification. This implementation is a working simulation prototype; the accepted gripper and camera-rate changes are recorded above; depth accuracy, complete workspace feasibility, and sensor-to-display timing remain limitations.

Hand orientation uses Tasks HandLandmarker handedness on unmirrored inference frames. The left-hand cross-product sign is corrected before constructing a proper rotation; missing handedness or degenerate palm landmarks are dropped. See [upstream handedness clarification](https://github.com/google-ai-edge/mediapipe/issues/6376).

The HUD always shows the current motion gate (calibration needed, calibrating, paused, tracking lost, controller error, or following hand). Opening/closing an observer page no longer pauses the controlling page. `GET /api/state` exposes diagnostics without acquiring control.

## Automatic local recordings and offline debugging

Every camera session automatically starts video recording (no audio). Chunks are saved to `recordings/<session-id>/camera.webm` (or `.mp4` where supported) about once per second; no download button is required. The HUD shows `REC`, the session ID, and confirmed saved bytes. Recording failures stop the camera and show an error. Stop camera flushes the final video chunk and telemetry before closing the session. Abrupt browser/process termination can leave the last chunk incomplete; previously acknowledged chunks remain on disk. Recordings are retained until you remove them and are ignored by Git.

Each folder also contains:

- `events.jsonl`: timestamped raw image/world hand landmarks, handedness, inference times, input commands and clutch/enable actions, robot state at ~50 Hz, and actual rendered TCP/jaw samples at ~30 Hz. Raw pre-filter targets and frame timestamps are retained for delay analysis.
- `metadata.json`: capture settings, video MIME/container, browser/wall-clock start times, initial robot/calibration state, workspace envelope, and source/model hashes.
- `chunks.jsonl`: ordered video chunk sizes, checksums and receipt timestamps for recovery/idempotent upload retries.

```sh
.venv/bin/python scripts/replay.py recordings/<session-id>
.venv/bin/python scripts/replay.py recordings/<session-id> --simulate
node scripts/reprocess-tracking.mjs recordings/<session-id>
```

The first command writes a tracking/error report. `--simulate` also replays recorded inputs through the current MuJoCo controller, using recorded simulation timestamps, and writes `replay.json`. The Node tool recalculates positions/orientations from the stored raw landmarks using the current mapping, without a camera or re-running inference. The saved video can be played directly in a normal video player. These tools allow mapping fixes to be checked against real recorded sessions.

## 100 ms tracking-delay target

The HUD's **frame→rendered TCP / jaw** values estimate position (P), rotation (R), and gripper (G) lag by matching raw hand targets at their browser frame timestamps against the actual rendered MuJoCo FK/jaw trajectory. These are separate from **frame→state**, which only acknowledges an input. Still, insufficient-motion, and poorly tracked/limit-bound windows show a status instead of a fabricated latency. Hold jitter is actual TCP RMS during steady-input windows.

This estimate starts when a camera frame is available to the browser; it cannot observe earlier sensor exposure/capture buffering or physical display scanout. It is an estimate from a 2.5 s trajectory window, not a latency guarantee for every frame.

`python scripts/tracking_benchmark.py` uses actual simulated FK with explicit modeled 30 Hz sampling, 29 ms processing/transport (measured live p95 plus transport allowance), and a 21.7 ms publication/render allowance. Current continuous-motion results are 85–98 ms across position/rotation/jaws; steady-hold position jitter is about 0.58 mm RMS under 2 mm-per-axis input noise. The same benchmark's 90% step settling is **132 ms for 1 cm** and **187 ms for 8 cm**. Thus **sub-100 ms final settling for all movements has not been achieved**, and complete physical webcam-to-display latency is not verified. Large moves and joint-bound orientations remain speed/reach constrained.

Filter background: [Casiez et al., 1€ filter](https://gery.casiez.net/1euro/). The coherence gating, deadbands and servo feedforward are application-specific extensions with separate jitter/latency regression tests.

For live-session results, run `.venv/bin/python scripts/analyze_live_latency.py recordings/<session-id>`. This writes `live-latency.json` with valid position/rotation/jaw lag estimates and steady-hold jitter. It reports null values when no valid motion windows were captured, rather than substituting acknowledgement latency.

The latest user preference keeps the existing 1.5 rad/s joint-speed caps and joint-stop braking. The live test before final deployment measured 220 ms position lag p50 (255 ms p95), 180 ms rotation lag p50, and 95 ms jaw lag p50. It saturated joint speed in about 65% of active samples and was near joint stops in about 25%. These live results take precedence over the simpler modeled benchmark; sub-100 ms is not guaranteed across those gestures. The final profile preserves calibration across this update, starts paused, and requires Enable control before motion resumes.
