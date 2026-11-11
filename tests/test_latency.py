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

def test_rotation_and_jaw_tracking_delay_under_100ms_for_feasible_motion():
 rotation=run(amplitude=0,rotation_amplitude=.15,frequency=.5,seconds=5.)
 jaw=run(amplitude=0,gripper_amplitude=.3,frequency=.5,seconds=5.)
 assert 0<=rotation['rotation_delay_ms']<100
 assert 0<=jaw['gripper_delay_ms']<100

def test_small_reachable_pose_changes_arrive_without_a_hold_band():
 tests=[dict(amplitude=.0005),dict(amplitude=0.,rotation_amplitude=np.deg2rad(.2)),
        dict(amplitude=0.,gripper_amplitude=.01)]
 for parameters in tests:
  result=run(kind='step',seconds=2.5,**parameters)
  assert result['step_90_percent_rendered_settle_ms']<300
