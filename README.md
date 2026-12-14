# GEEKBAR: Gestured End-Effector Kinematics-Based Action Retargeting

Teleoperate a Franka Panda in robosuite with one hand in front of a dual-camera iPhone, save the runs, and train
robomimic behaviour-cloning policies on them. Matteo Paz and Nicolas Rios, MIT 6.4210, Fall 2026.

[![GEEKBAR demo video](https://img.youtube.com/vi/HZC7PZOLNpg/maxresdefault.jpg)](https://www.youtube.com/watch?v=HZC7PZOLNpg)

**[Paper (PDF)](GEEKBAR.pdf)** · **[Video](https://www.youtube.com/watch?v=HZC7PZOLNpg)** ·
**[SETUP.md](SETUP.md)** (how it works, measurements)

![The teleoperation page: task and tracker controls, the simulated Panda, and the iPhone preview](docs/interface.png)

## What you need

A Mac with Xcode, an iPhone with two rear cameras, and a USB cable. Everything is in this repo.

- **Phone app**: open `cam-teleop/CamTeleop.xcodeproj` in Xcode, choose a signing team and the phone, and run.
- **Python environments and page dependencies**:

```sh
npm ci
python3 -m venv .venv       && .venv/bin/pip install -r requirements.txt              # page server, receiver
python3 -m venv .venv-panda && .venv-panda/bin/pip install -r requirements-panda.txt  # simulator
python3 -m venv .venv-bc    && .venv-bc/bin/pip install -r requirements-bc.txt        # training (see the file's header for robomimic)
cd cam-teleop                                                                         # hand tracker (details: cam-teleop/README.md)
uv venv --python 3.11 .venv-track && uv pip install --python .venv-track/bin/python -r requirements-track.txt
.venv-track/bin/python hand_model.py --setup --model wilor
```

## Run

Plug the phone in, open CamTeleop on it, then:

```sh
npm run hand:camteleop   # WiLoR tracker + relay (npm run hand:mediapipe for the MediaPipe tracker)
npm start                # the page, port 8000
npm run panda            # the simulator, port 8001
```

Open http://127.0.0.1:8000/panda.html in Chrome, press **Calibrate** (eight prompts), then **Enable control**.
The space bar closes and opens the gripper (the **Gripper** button switches to a finger pinch). **Save run**
works once the task's check has passed. **Refocus** focuses the phone once on the centre of its picture and holds it.

## Train and roll out

```sh
npm run bc:prepare -- lift-clean recordings/panda-clean/lift.hdf5
npm run bc:train   -- lift-clean --algo bc
npm run bc:rollout -- lift-clean/bc-s1
```

The recorded demonstrations and robomimic's datasets are not in git (see SETUP.md).

## Tests

```sh
npm test            # receiver, camera adapter, tracker relay, hand maths
npm run test:panda  # simulator and arm controller
npm run test:bc     # action encoding
```
