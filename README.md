# Motiontrack

Local webcam teleoperation of a MuJoCo KUKA iiwa 14, with a split camera and simulation view. MediaPipe runs in a browser worker with GPU inference and CPU fallback. Hand poses, raw tracking landmarks, recordings, and control telemetry stay on the loopback process and local disk.

[Servo review with diagrams](output/pdf/motiontrack-servo-review.pdf) · [Validation history](VALIDATION.md)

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

1. Start the camera and choose **Calibrate**. Face the laptop with one whole hand visible.
2. Hold your hand at a comfortable center with an open hand. Start palm down, then lift your fingertips about 45° so the laptop can see your palm. When the pose is ready, press **Space** or choose **Capture**. This pose sets the center, the hand to track, and the palm-down reference.
3. Follow the prompts for **left**, **right**, **up**, **down**, **near** (toward your chest), and **far** (toward the laptop). Reach comfortably in the prompted direction and keep the other two coordinates near center. Keep the same wrist tilt as at center and hold each pose briefly before capturing it. The app prompts you to recapture a pose if the fit needs more separation or straighter motion.
4. After calibration succeeds, bring your hand to center and select **Enable control**. Moving toward the laptop commands the far side of the robot's workspace, and moving right commands the robot's right. Your tilted reference pose points the gripper straight down. Opening your hand opens the jaws, and making a fist closes them. Recalibrate if you move the camera, change your seating position, or switch hands.
5. **Esc**, **Stop**, camera off, window blur, or tab hiding pauses control. Tracking loss holds the jaw setpoint and stops arm commands. The engine times out after 120 ms without a fresh pose. Recalibration pauses motion until you enable control again.

## Interface

Open [/hand](http://127.0.0.1:8000/hand) for the articulated mesh hand. It uses the same calibration, servo, and workspace box. The palm follows the simulated tool pose and the fingers curl with the simulated jaw opening. Switch views using the link in the HUD.

Two edge-to-edge panes: mirrored camera with skeleton/bounding box overlay, and MuJoCo simulation. Controls, calibration status and timing stats live in the top-right monospace HUD. There are no header, cards, or separate control panels. The default simulation camera represents your eye position with the robot ahead and to your right: behind the base (−X), slightly on its left (+Y), and above it (+Z). Robot +X points away from you, +Y to your left, and +Z up; orbit dragging remains available.

The sim overlays the geometric position error (TCP → target, in meters), a chained P (red), I (green), D (blue) velocity sum, feedforward F (cyan), and the clipped net velocity command (yellow, from TCP). Velocity vectors use 0.25 meters of display length per m/s. HUD values are vector magnitudes in m/s. These are actual controller terms from the simulation, zeroed when control pauses or tracking times out.

## iPhone stereo depth

Stereo Bridge sends synchronized wide and secondary images, per-camera intrinsics, and the factory translation and rotation between the cameras. The Mac rectifies both images into a common frame and fits a 21-point MediaPipe skeleton independently in each. Older bridge builds omit the relative rotation and use the parallel-lens approximation.

The depth network takes a rectified stereo crop around the palm. It estimates disparity, which the viewer converts to meters using the focal length and signed camera baseline. Multiple interior palm measurements vote for wrist depth after compensating for the wrist-to-knuckle offsets. The fit must agree with the observed skeleton projections. The tabletop continues processing synchronized pairs while the network runs. Two skeletons can confirm current depth by triangulation and apparent palm size, with a recent network result refining the estimate. When those cues are unavailable, matching textured patches inside the palm across both images supplies another metric measurement. The same wrist and orientation checks apply. The bundled 160 × 120 grayscale ETH3D weights run locally with OpenVINO. [HITNet](https://github.com/google-research/google-research/tree/master/hitnet) · [ONNX weights](https://github.com/nburrus/stereodemo/releases/tag/v0.1-hitnet)

Open the [hand tabletop](http://127.0.0.1:8000/tabletop.html) with both rear cameras aimed at your hand. Press **R** once to recenter. The first reliable pose sets the wrist origin and maps the hand to the palm-down home pose. Tracking holds the last pose during gaps and resumes from the same origin when the hand returns. **Esc** stops tracking. Local +Y points toward the knuckles, +Z points out of the palm, and +X is their cross product. The [block workspace](http://127.0.0.1:8000/hand?stereo=1) and [Panda workspace](http://127.0.0.1:8000/panda.html) use **Calibrate** and **Enable control**. At 1×, measured wrist displacement maps meter for meter within the scene limits. Pinch the thumb to any fingertip to grasp and release to open. The Panda arm still has joint, reach, and controller limits.

Choose **Mouse** to use the tabletop without the iPhone. Move the pointer to aim, click to close or open the grip, and scroll to raise or lower the hand.

In iPhone mode, the preview’s **ms to draw** reading measures from Mac receipt of a stereo pair to the first sim render using that pose. Phone capture, network transit, and display scan-out add to that time.

### Live capture

Install [Xcode](https://developer.apple.com/xcode/), open `ios/StereoBridge.xcodeproj`, and select your signing team and USB-connected iPhone in Xcode. Run the app on the phone. Enable Developer Mode if prompted, and allow camera and local-network access. [Apple's device setup instructions](https://developer.apple.com/documentation/xcode/running-your-app-on-simulated-or-physical-devices)

Connect the phone and Mac to the same local network. On the Mac, run:

```sh
export STEREO_TOKEN="$(openssl rand -hex 16)"
printenv STEREO_TOKEN
scutil --get LocalHostName
.venv/bin/uvicorn stereo_server:app --host 0.0.0.0 --port 8765
```

Enter `http://<MacLocalHostName>.local:8765` and the token in Stereo Bridge, then tap **Start streaming**. Open the [stereo viewer](http://127.0.0.1:8765/stereo) on the Mac. The bridge prefers the wide and ultrawide cameras and reads each frame's intrinsics and the factory camera translation. The viewer keeps the latest pair in memory. [Apple’s multicamera and calibration documentation](https://developer.apple.com/videos/play/wwdc2019/249/)

For a wired connection, leave Stereo Bridge open on the USB-connected iPhone. Start the relay on the Mac with the same `STEREO_TOKEN` as the receiver. Use the physical iPhone UDID from Xcode’s Devices and Simulators window.

```sh
python3 scripts/stereo_usb.py <iPhone-UDID>
```

The bridge uses USB while the relay is connected and resumes uploads to the configured network address when the relay disconnects.

### Spatial video

Run `npm run stereo` on the Mac. Record a Spatial video in landscape in the iPhone Camera app and transfer the unmodified original MOV to the Mac. Import a frame with the command below, or add `--play` to stream the clip. This path can use the iPhone’s Camera app directly.

```sh
swift scripts/spatial-stereo.swift clip.mov --at 1.0
```

The importer reads the baseline and horizontal field of view from the clip and derives centered intrinsics. Published iPhone 16 Pro Spatial Video calibration is a 19.2 mm baseline and 63.4° horizontal field of view. At 1920×1080 that gives about 1554 px focal length. Those values describe the rectified clip. The live stream supplies capture-format calibration. [SVD paper](https://sinrg.org/papers/svd-mm-2025-paper.pdf) · [Apple's iPhone 16 Pro dimensional drawing](https://developer.apple.com/download/files/accessories/dimensional-drawings/iphone-16-pro.pdf)

The importer uses AVFoundation on macOS 14 or later and falls back to FFmpeg with multiview HEVC support if needed.

## Control

**Hand pose.** The perspective fit uses a fixed palm scale to reduce frame-to-frame depth jumps. Low-confidence landmarks and unexpected handedness are rejected. A plausible motion proceeds on the current frame. An implausible jump requires confirmation on the next frame. Calibration captures use a short window of fresh, steady poses. Position, rotation, and jaw smoothing respond continuously to small movements and adapt to coherent motion. The servo uses feedforward during consistent motion and suppresses it on reversal or stale input.

**Workspace.** Calibration fits a right-handed orthogonal frame from the three pairs of reach poses. It scales the two sides of each axis separately, so different distances from center can still reach their corresponding robot limits. Near, center, and far anchor relative depth in the operator's frame. The wrist follows relative rotations from the captured wrist reference. The robot's control region uses the front half of its sampled tool center point (TCP) reach envelope, where model X is zero or positive. Both views show the irregular reach boundary and its enclosing box. Calibration maps movement across the front reach region. The wrist goal is projected onto the iiwa's feasible elbow range. When tilting the gripper suffices, the projection preserves the requested TCP.

**Servo.** The Cartesian PID uses post-step MuJoCo FK, measured-velocity damping, and integral anti-windup. Mink and DAQP solve a world-frame twist at the 5 ms physics timestep. The solve includes arm-only bounds, a 1.5 rad/s joint velocity cap, and a 40 rad/s² command acceleration limit. Joint-stop braking takes priority and allows bounded inward recovery. Weak Jacobian directions receive additional damping, and redundant joint motion favors a usable posture. A sustained stall can trigger a contact-screened posture change, which yields when the operator moves the goal. The bounded least-squares fallback and bounded hold/retry cover numerical solver failures. The jaw joints use a separate continuous filter, synchronized motion, and an 80 mm/s per-jaw target speed limit.

Three.js renders MuJoCo's compiled mesh vertices and world geom transforms. It does not run a separate arm kinematic model. The arm model is MuJoCo Menagerie’s iiwa 14; its BSD license is in `models/KUKA-LICENSE`.

## Measurement and limitations

```sh
npm test
.venv/bin/python scripts/benchmark.py
```

The UI reports inference duration, IK and physics time, and observed camera and servo rates. The engine publishes completed physics steps and sends the newest state if it catches up several steps at once. **Frame → state** measures when the engine acknowledges an input. **Frame → rendered TCP / jaw** estimates trajectory lag against the rendered robot. The estimate starts at the browser frame callback and excludes sensor exposure, capture buffering, and display scanout.

**Acceptance update (2026-10-28): the user accepted the available camera rate and requested measured latency; the original <10 ms / >100 camera fps target is not established.** Most laptop cameras deliver 30 or 60 fps. Requesting 120 fps cannot override hardware. A 200 Hz physics timestep is not a measured 200 Hz webcam loop; event-loop scheduling can also reduce real-time update rate. Benchmark results are recorded in VALIDATION.md.

Monocular translation fits projected palm landmarks using an approximate focal length of 0.9 image widths. The depth anchors calibrate the operating range in this relative estimate. Depth and foreshortening errors can still occur, especially for a partially hidden or edge-on palm. The grip estimate uses finger extension.

The user accepted an unspecified parallel gripper (2026-10-28). The simulation uses a generic gripper with 50 mm total commanded travel and approximate dimensions and mass. Wrist orientation and contact can reduce the usable range within the position envelope. MuJoCo simulates contacts, and stall recovery screens candidate postures and sampled paths for penetration.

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

- `events.jsonl`: timestamped raw image/world hand landmarks, handedness, inference times, input commands and calibration/enable actions, robot state at ~50 Hz, and actual rendered TCP/jaw samples at ~30 Hz. Raw pre-filter targets and frame timestamps are retained for delay analysis.
- `metadata.json`: capture settings, video MIME/container, browser/wall-clock start times, initial robot/calibration state, workspace envelope, and source/model hashes.
- `chunks.jsonl`: ordered video chunk sizes, checksums and receipt timestamps for recovery/idempotent upload retries.

```sh
.venv/bin/python scripts/replay.py recordings/<session-id>
.venv/bin/python scripts/replay.py recordings/<session-id> --simulate
node scripts/reprocess-tracking.mjs recordings/<session-id>
```

The first command writes a tracking/error report. `--simulate` also replays recorded inputs through the current MuJoCo controller, using recorded simulation timestamps, and writes `replay.json`. It restores the recorded calibration from its captured poses or from center and radius in older recordings. The Node tool recalculates positions/orientations from the stored raw landmarks using the current mapping, without a camera or re-running inference. The saved video can be played directly in a normal video player. These tools allow mapping fixes to be checked against real recorded sessions.

## Tracking delay and pose arrival

The HUD's **frame→rendered TCP / jaw** values estimate position (P), rotation (R), and gripper (G) lag by matching raw hand targets at their browser frame timestamps against the actual rendered MuJoCo FK/jaw trajectory. These are separate from **frame→state**, which only acknowledges an input. Still, insufficient-motion, and poorly tracked/limit-bound windows show a status instead of a fabricated latency. Hold jitter is actual TCP RMS during steady-input windows.

The HUD fits a 2.5 s trajectory window. Pose arrival uses the time for the actual simulated TCP to enter and stay within 10% of the final pose change.

`.venv/bin/python scripts/tracking_benchmark.py` uses actual simulated FK with modeled 30 Hz sampling, 29 ms processing/transport, and 21.7 ms publication/render delay. The November 11 review measured **74–88 ms** of modeled continuous-motion lag across position, rotation, and jaws, plus **112 ms** and **182 ms** to settle 10 mm and 80 mm position steps. Large moves and limit-bound orientations can take longer at the retained speed limits. The latest live results are from the recording before this controller revision. [Validation history](VALIDATION.md)

For live-session results, run `.venv/bin/python scripts/analyze_live_latency.py recordings/<session-id>`. This writes `live-latency.json` with valid position/rotation/jaw lag estimates and steady-hold jitter. It reports null values when no valid motion windows were captured, rather than substituting acknowledgement latency.
