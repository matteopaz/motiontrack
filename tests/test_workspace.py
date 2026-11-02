import numpy as np
from control import Controller

def test_calibrated_edge_uses_directional_reach_and_tail_never_exceeds_it():
 c=Controller();cal=c.cal;cal.begin([0,0,0]);cal.sample([.2,0,0]);cal.finish()
 for direction in c.envelope.directions:
  limit=c.envelope.radius(direction)
  assert limit>.15
  edge=cal.map(direction*.2)-cal.output_center
  assert np.isclose(np.linalg.norm(edge),limit*.95)
  outside=cal.map(direction*100)-cal.output_center
  assert np.linalg.norm(outside)<=limit+1e-10
 assert c.envelope.radius([1,0,0])>.5 # replaces the arbitrary 28 cm cap

def test_directional_mapping_is_continuous_across_mesh_faces():
 c=Controller();cal=c.cal;cal.begin([0,0,0]);cal.sample([.2,0,0]);cal.finish()
 for d in c.envelope.directions:
  a=cal.map((d+[1e-7,0,0])*.2);b=cal.map((d-[1e-7,0,0])*.2)
  assert np.linalg.norm(a-b)<1e-5

def test_cardinal_calibrated_edges_are_reachable_in_the_actual_model():
 import mink
 c=Controller();config=mink.Configuration(c.model)
 task=mink.FrameTask('tcp','site',position_cost=1.,orientation_cost=0.,lm_damping=.01)
 for direction in np.eye(3).tolist()+(-np.eye(3)).tolist():
  config.update(c.data.qpos);direction=np.array(direction)
  # Follow the ray from center, so the numerical solver stays on a reachable branch.
  for fraction in np.linspace(0,.95,20):
   target=c.envelope.center+direction*c.envelope.radius(direction)*fraction
   task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3.identity(),target))
   for _ in range(30):
    if np.linalg.norm(config.data.site('tcp').xpos-target)<.003:break
    velocity=mink.solve_ik(config,[task],.04,solver='daqp',limits=[mink.ConfigurationLimit(c.model)])
    config.integrate_inplace(velocity,.04)
  assert np.linalg.norm(config.data.site('tcp').xpos-target)<.01
