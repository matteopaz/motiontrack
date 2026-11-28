import os
from pathlib import Path
import xml.etree.ElementTree as E
root=Path(__file__).resolve().parents[1]
p=root/'vendor/menagerie/kuka_iiwa_14'
t=E.parse(p/'iiwa14.xml'); r=t.getroot()
# MuJoCo resolves meshdir against the model file's folder, so keep it
# relative to models/ and the generated scene works in any checkout.
r.find('compiler').set('meshdir',Path(os.path.relpath(p/'assets',root/'models')).as_posix())
r.find('option').set('timestep','0.005')
b=r.find(".//body[@name='link7']")
g=E.SubElement(b,'body',name='gripper',pos='0 0 0.055')
E.SubElement(g,'geom',type='box',size='0.045 0.028 0.025',mass='0.3',rgba='0.18 0.22 0.28 1')
E.SubElement(g,'site',name='tcp',pos='0 0 0.10',size='0.008',rgba='0 1 0 1')
for name,sign in [('left',1),('right',-1)]:
 f=E.SubElement(g,'body',name=name,pos=f'{sign*.012} 0 0.055')
 E.SubElement(f,'joint',name=name,type='slide',axis=f'{sign} 0 0',range='0 0.025',damping='8',
              solreflimit='0.01 1',solimplimit='0.95 0.99 0.001')
 E.SubElement(f,'geom',type='box',size='0.007 0.018 0.035',mass='0.04',rgba='0.65 0.7 0.75 1')
 E.SubElement(r.find('actuator'),'position',joint=name,kp='400',ctrlrange='0 0.025')
for name in ['gripper','left','right']:
 E.SubElement(r.find('contact'),'exclude',body1='link7',body2=name)
for name in ['left','right']:
 E.SubElement(r.find('contact'),'exclude',body1='link6',body2=name)
# Controller.step projects the two slides onto a shared stroke. The soft
# joint equality can kick the jaws when the arm velocity drives accelerate.
# Exclude jaw-to-jaw contact so a transient slide excursion cannot wedge them.
E.SubElement(r.find('contact'),'exclude',body1='left',body2='right')
# DiffIK outputs joint velocities directly; avoid a second position servo
# integrating tiny targets and fighting the Cartesian controller.
for actuator in list(r.find('actuator'))[:7]:
 name=actuator.get('name');joint=actuator.get('joint');r.find('actuator').remove(actuator)
 E.SubElement(r.find('actuator'),'velocity',name=name,joint=joint,kv='600',ctrlrange='-1.5 1.5')
# Restore arm-first ordering used by the controller.
a=r.find('actuator');a[:]=list(a)[2:]+list(a)[:2]
r.remove(r.find('keyframe'))
E.SubElement(r.find('worldbody'),'geom',name='floor',type='plane',size='2 2 0.1',rgba='0.08 0.1 0.14 1')
t.write(root/'models/scene.xml')
