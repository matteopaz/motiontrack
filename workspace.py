"""Directional TCP reach, solved from the actual iiwa joint limits with Mink.

Position-only reach is orientation dependent in use: this envelope is the outer
position boundary, not a promise that every tool orientation is feasible there.
"""
import hashlib,json
from pathlib import Path
import numpy as np
import mujoco
import mink
from scipy.spatial import ConvexHull

CENTER=np.array([.35,0.,.60])

def build_envelope(model,subdivisions=2):
    # Geodesic octahedron directions, including exact cardinal rays.
    points=[np.array(v,float) for v in [(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)]]
    for _ in range(subdivisions):
        hull=ConvexHull(points);edges=set()
        for tri in hull.simplices:
            for a,b in zip(tri,np.roll(tri,1)):edges.add(tuple(sorted((a,b))))
        old=list(points)
        for a,b in edges:
            p=old[a]+old[b];points.append(p/np.linalg.norm(p))
    directions=np.array(points)
    config=mink.Configuration(model)
    q=model.qpos0.copy();q[:7]=[0,.6,0,-1.4,0,1.1,0];config.update(q)
    task=mink.FrameTask('tcp','site',position_cost=1.,orientation_cost=0.,lm_damping=.01)
    limits=[mink.ConfigurationLimit(model)]
    rotation=mink.SO3.identity()
    def solve(target,iterations=35):
        task.set_target(mink.SE3.from_rotation_and_translation(rotation,target))
        for _ in range(iterations):
            if np.linalg.norm(config.data.site('tcp').xpos-target)<.002:return True
            dq=mink.solve_ik(config,[task],.04,solver='daqp',limits=limits,damping=1e-6)
            config.integrate_inplace(dq,.04)
        return np.linalg.norm(config.data.site('tcp').xpos-target)<.004
    if not solve(CENTER,100):raise RuntimeError('Workspace center IK failed')
    center_q=config.q.copy();radii=[]
    for direction in directions:
        config.update(center_q);last=0.
        for r in np.arange(.02,1.6,.02):
            p=CENTER+direction*r
            # Keep the gripper TCP above the table, and out of the base column.
            if p[2]<.13 or (np.linalg.norm(p[:2])<.16 and p[2]<.46):break
            if not solve(p):break
            last=float(r)
        radii.append(last)
    return dict(center=CENTER.tolist(),directions=directions.tolist(),radii=radii,reference='position-only Mink continuation, joint limits + table/base envelope')

class ReachEnvelope:
    def __init__(self,description):
        self.description=description;self.center=np.array(description['center'])
        self.directions=np.array(description['directions']);self.radii=np.array(description['radii'])
        # Surface triangles define a conservative, continuous radial boundary.
        self.faces=ConvexHull(self.directions).simplices
        self.description['faces']=self.faces.tolist()
        self.vertices=self.directions*self.radii[:,None]
        self.inverses=[]
        for face in self.faces:
            try:self.inverses.append(np.linalg.inv(self.vertices[face].T))
            except np.linalg.LinAlgError:self.inverses.append(None)
    def radius(self,direction):
        direction=np.asarray(direction,float)
        if np.linalg.norm(direction)<1e-9:return float(np.min(self.radii))
        direction=direction/np.linalg.norm(direction)
        hits=[]
        for inv in self.inverses:
            if inv is None:continue
            weights=inv@direction
            if np.all(weights>=-1e-9) and weights.sum()>0:hits.append(1/weights.sum())
        return min(hits) if hits else float(np.min(self.radii))
    @classmethod
    def load(cls,model,path):
        path=Path(path)
        # Include robot geometry/limits and algorithm version in cache identity.
        signature=hashlib.sha256((str(model.nq)+str(model.jnt_range.tolist())+str(model.body_pos.tolist())+'ray-v2').encode()).hexdigest()
        if path.exists():
            desc=json.loads(path.read_text())
            if desc.get('signature')==signature:return cls(desc)
        desc=build_envelope(model);desc['signature']=signature
        path.write_text(json.dumps(desc,indent=2)+'\n');return cls(desc)
