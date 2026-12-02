# Motiontrack

Drive a Franka Panda in robosuite with one hand held in front of an iPhone, save the runs, and train robomimic
policies on them. Final project for 6.4210.

- **[SETUP.md](SETUP.md)**: how the system is put together, how to run it, and what has been measured.
- **[AGENTS.md](AGENTS.md)**: working notes, and every iteration with where it lives in git.

## Run

Three local servers and one page (details and first-time setup in SETUP.md):

```sh
npm run stereo   # receives the phone's camera frames, port 8765
npm start        # serves the page, port 8000
npm run panda    # the simulator, port 8001
```

Open http://127.0.0.1:8000/panda.html, start the Stereo Bridge app on the phone, press **Calibrate**, then
**Enable control**. The space bar closes and opens the gripper; **Save run** keeps a run.

## Train and roll out

```sh
npm run bc:prepare -- can-nico recordings/panda/can.hdf5 --take 150
npm run bc:train -- can-nico --algo bc
npm run bc:rollout -- can-nico/bc-s1
```

## Tests

```sh
npm test            # page server, phone receiver, hand-tracking maths
npm run test:panda  # simulator and arm controller
npm run test:bc     # action encoding of the training harness
```
