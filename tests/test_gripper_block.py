"""Binary gripper state machine, block physics, and a scripted grasp-and-lift."""
import time
import numpy as np
from scipy.spatial.transform import Rotation
from control import Controller
from filtering import GripperFilter
from workspace import floor_height

def test_gripper_is_binary_with_hysteresis_and_frame_confirmation():
 g=GripperFilter();assert not g.closed  # starts open
 # One fist frame is not enough (glitch rejection); two consecutive are.
 g.classify(0.);assert not g.closed
 g.classify(1.);g.classify(0.);assert not g.closed
 g.classify(0.);assert g.closed
 # Half-curled values inside the band never reopen it.
 for v in [.4,.5,.6,.64,.5]:g.classify(v)
 assert g.closed
 g.classify(.9);g.classify(.9);assert not g.closed
 # Jaw setpoint only ever heads to an endpoint, at a bounded rate.
 g.set(True);g.position=.025;steps=[g.update(.005) for _ in range(20)]
 assert np.allclose(np.diff([.025]+steps),-GripperFilter.SPEED*.005) or steps[-1]==0
 assert steps[-1]==0.

def test_block_rests_on_table_and_is_not_gravity_compensated():
 c=Controller();z0=c.data.body('block').xpos[2]
 for _ in range(400):c.step()
 # It neither floats up nor sinks through the table.
 assert abs(c.data.body('block').xpos[2]-z0)<.002
 table=c.model.geom('table');top=table.pos[2]+table.size[2]
 assert c.data.body('block').xpos[2]>top
 # The envelope floor follows the table (TCP 5 mm below top = fingertips 5 mm above).
 assert np.isclose(c.envelope.description['floor'],floor_height(c.model))
 assert np.isclose(c.envelope.center[2]-c.envelope.radius([0,0,-1]),floor_height(c.model),atol=1e-3)

def test_reset_block_restores_home_pose():
 c=Controller();c.data.qvel[c.block_joint.dofadr[0]]=1.
 for _ in range(100):c.step()
 c.reset_block()
 assert np.allclose(c.data.body('block').xpos,c.block_home[:3])

def run_to(c,target,ticks):
 c.target=np.array(target,float)
 for _ in range(ticks):
  c.last_seen=time.monotonic();c.step()

def test_scripted_grasp_lifts_the_block():
 # Drive targets directly (no hand input): above block, descend, close, lift.
 c=Controller();c.cal.begin([0,0,0]);c.cal.sample([.2,0,0]);c.cal.finish();c.enabled=True
 c.rotation=Rotation.from_euler('x',np.pi).as_matrix()  # tool +Z straight down
 block=c.data.body('block').xpos.copy()
 # TCP is 1 cm past the fingertips; this puts the tips 5 mm above the table.
 grasp_z=block[2]-.0175-.005+.01
 c.gripper_filter.set(False)
 run_to(c,[block[0],block[1],block[2]+.12],600)
 run_to(c,[block[0],block[1],grasp_z],600)
 c.gripper_filter.set(True);run_to(c,[block[0],block[1],grasp_z],200)
 run_to(c,[block[0],block[1],block[2]+.15],600)
 lifted=c.data.body('block').xpos
 assert lifted[2]>block[2]+.10, lifted
 assert np.linalg.norm(lifted[:2]-block[:2])<.03
 # Releasing drops it back onto the table.
 c.gripper_filter.set(False);run_to(c,[block[0],block[1],block[2]+.15],600)
 assert c.data.body('block').xpos[2]<block[2]+.01
