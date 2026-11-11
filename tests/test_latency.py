from scripts.tracking_benchmark import run
import numpy as np

def test_rendered_tcp_tracking_delay_under_100ms_for_feasible_continuous_motion():
 for frequency in [.5,1.,1.5]:
  report=run(frequency=frequency,seconds=5.)
  assert 0<=report['tracking_delay_ms']<100
  assert .9<report['amplitude_ratio']<1.11
  assert report['delay_aligned_error_rms_m']<.003

def test_steady_hold_reduces_actual_tcp_and_wrist_jitter():
 report=run(kind='hold',amplitude=0,noise=.002,rotation_noise=np.deg2rad(.5),seconds=5.)
 assert report['tcp_jitter_rms_m']<.001
 assert report['rotation_jitter_rms_rad']<np.deg2rad(.4)

def test_rotation_tracking_delay_under_100ms_for_feasible_motion():
 rotation=run(amplitude=0,rotation_amplitude=.15,frequency=.5,seconds=5.)
 assert 0<=rotation['rotation_delay_ms']<100

def test_binary_gripper_reaches_90_percent_travel_within_180ms_of_the_gesture_frame():
 # Budget: 1 confirmation frame (33 ms) + 29 ms processing + 21.7 ms render
 # allowance = 84 ms of pipeline, plus a 25 ms setpoint stroke at 1 m/s and
 # the jaw servo's ~20 ms time constant. Measured ~167 ms close, ~132 ms open.
 jaw=run(kind='grip_step',amplitude=0,seconds=4.)
 assert jaw['gripper_close_ms'] is not None and jaw['gripper_close_ms']<180
 assert jaw['gripper_open_ms'] is not None and jaw['gripper_open_ms']<180
