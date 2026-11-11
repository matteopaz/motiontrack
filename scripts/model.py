"""Generate models/scene.xml from MuJoCo Menagerie's iiwa 14.

Run once after cloning (``python3 scripts/model.py``). The output embeds an
absolute mesh path, so it is regenerated per machine rather than edited by hand.

What this adds on top of the stock Menagerie arm:

* a generic parallel-jaw gripper on link 7 with a ``tcp`` site between the
  fingertips (the point the controller tracks);
* joint-velocity actuators for the arm (differential IK outputs velocities);
* a static table and one free-floating block, so grasps can be tested.

Joint/DOF order matters to the rest of the code: the robot subtree comes first
(qpos[0:7] arm, qpos[7:9] jaws), and the block's free joint comes last
(qpos[9:16] = xyz + wxyz quaternion, qvel[9:15]).
"""
from pathlib import Path
import xml.etree.ElementTree as E

root = Path(__file__).resolve().parents[1]
p = root / 'vendor/menagerie/kuka_iiwa_14'
t = E.parse(p / 'iiwa14.xml')
r = t.getroot()
r.find('compiler').set('meshdir', str(p / 'assets'))
# 5 ms physics step = the controller's 200 Hz servo rate.
r.find('option').set('timestep', '0.005')

# ---------------------------------------------------------------------------
# Gripper. A palm box, a TCP site 10 cm out along tool +Z, and two slide jaws.
# Each jaw's slide range is 0 (closed, 1 cm gap between inner faces) to
# 25 mm (open, 6 cm gap). Inner face x = 0.012 - 0.007 + displacement.
# ---------------------------------------------------------------------------
b = r.find(".//body[@name='link7']")
g = E.SubElement(b, 'body', name='gripper', pos='0 0 0.055')
E.SubElement(g, 'geom', type='box', size='0.045 0.028 0.025', mass='0.3', rgba='0.18 0.22 0.28 1')
E.SubElement(g, 'site', name='tcp', pos='0 0 0.10', size='0.008', rgba='0 1 0 1')
for name, sign in [('left', 1), ('right', -1)]:
    f = E.SubElement(g, 'body', name=name, pos=f'{sign*.012} 0 0.055')
    # solreflimit 0.01 (= 2 timesteps, MuJoCo's stiffest safe value) instead of
    # the default 0.02: the jaws are so light that the default soft limit let
    # them overshoot their stroke by several mm whenever the wrist accelerated.
    E.SubElement(f, 'joint', name=name, type='slide', axis=f'{sign} 0 0', range='0 0.025', damping='8',
                 solreflimit='0.01 1')
    # High friction + torsional friction (condim 4) so a pinched block does not
    # slip or spin out under the arm's accelerations.
    E.SubElement(f, 'geom', type='box', size='0.007 0.018 0.035', mass='0.04', rgba='0.65 0.7 0.75 1',
                 friction='1.5 0.02 0.001', condim='4')
    # Position servo: kp=400 N/m gives ~5 N squeeze per jaw on the 35 mm
    # block (12.5 mm short of the closed setpoint), ~15 N of friction against
    # 0.5 N of weight. Stiffer was tried: kp=1000 on 40 g jaws at a 5 ms step
    # (omega*dt ~ 0.8) went unstable. Damping 8 -> ~20 ms time constant. The
    # controller also rate-limits the setpoint.
    E.SubElement(r.find('actuator'), 'position', joint=name, kp='400', ctrlrange='0 0.025')
# The gripper sits flush with link 7; ignore those always-touching pairs.
for name in ['gripper', 'left', 'right']:
    E.SubElement(r.find('contact'), 'exclude', body1='link7', body2=name)
for name in ['left', 'right']:
    E.SubElement(r.find('contact'), 'exclude', body1='link6', body2=name)
# No left/right equality coupling. The earlier model tied the jaws together
# with a joint equality constraint; under ordinary wrist accelerations that
# soft constraint fought the two position servos and joint limits and let the
# jaws drift ~25 mm apart (well outside their 25 mm stroke). Each jaw instead
# gets the same setpoint from its own servo, which keeps them within ~2-3 mm
# during hard arm moves and exactly together at rest.
# Motor/gearbox reflected inertia ("armature"). Menagerie's iiwa has none, so
# the distal wrist joints had ~0.002 kg m^2 behind a kv=600 velocity servo:
# effectively instantaneous velocity changes that jerk the light jaws
# (measured: ~13 mm jaw error during hard moves without it, ~2.5 mm with it;
# TCP tracking delay and step settling unchanged). Real geared joints have far
# more; 0.1 kg m^2 matches what Menagerie uses for comparable arms (Panda).
for k in range(1, 8):
    r.find(f".//joint[@name='joint{k}']").set('armature', '0.1')

# DiffIK outputs joint velocities directly; avoid a second position servo
# integrating tiny targets and fighting the Cartesian controller.
for actuator in list(r.find('actuator'))[:7]:
    name = actuator.get('name')
    joint = actuator.get('joint')
    r.find('actuator').remove(actuator)
    E.SubElement(r.find('actuator'), 'velocity', name=name, joint=joint, kv='600', ctrlrange='-1.5 1.5')
# Restore arm-first ordering used by the controller (ctrl[0:7] arm, ctrl[7:9] jaws).
a = r.find('actuator')
a[:] = list(a)[2:] + list(a)[:2]
r.remove(r.find('keyframe'))

world = r.find('worldbody')
E.SubElement(world, 'geom', name='floor', type='plane', size='2 2 0.1', rgba='0.08 0.1 0.14 1')

# ---------------------------------------------------------------------------
# Task props. workspace.py reads the table top from the 'table' geom and uses
# it as the floor of the reachable envelope, so the TCP can never be commanded
# into the table. The table top (z = 0.20 m) is chosen so grasp height sits at
# the calibrated edge of the downward reach: push your hand a little past
# where you calibrated and the fingers settle just above the surface.
# ---------------------------------------------------------------------------
TABLE_TOP = 0.20
E.SubElement(world, 'geom', name='table', type='box', pos=f'0.55 0 {TABLE_TOP/2}',
             size=f'0.30 0.45 {TABLE_TOP/2}', rgba='0.22 0.25 0.29 1', friction='1 0.01 0.001')
# 35 mm, 50 g cube: 12.5 mm of clearance per side inside the 60 mm open jaws,
# light enough that ~10 N of total squeeze holds it with a large margin.
HALF = 0.0175
blk = E.SubElement(world, 'body', name='block', pos=f'0.50 0 {TABLE_TOP+HALF+1e-4}')
E.SubElement(blk, 'freejoint', name='block')
E.SubElement(blk, 'geom', name='block', type='box', size=f'{HALF} {HALF} {HALF}', mass='0.05',
             rgba='0.95 0.45 0.15 1', friction='1.5 0.02 0.001', condim='4')

t.write(root / 'models/scene.xml')
