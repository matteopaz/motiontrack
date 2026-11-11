"""Directional TCP reach, solved from the actual iiwa joint limits with Mink.

The calibration maps the operator's hand sweep onto this envelope: for every
direction from the workspace center we store how far the TCP can actually go.
It is computed once and cached in models/workspace.json.

Position-only reach is orientation dependent in use: this envelope is the outer
position boundary, not a promise that every tool orientation is feasible there.
"""
import hashlib,json
from pathlib import Path
import numpy as np
import mujoco
import mink
from scipy.spatial import ConvexHull

# Hand position at clutch keydown maps here (robot base frame, meters).
CENTER=np.array([.35,0.,.60])
# Without a 'table' geom, keep the TCP this high above the floor plane.
DEFAULT_FLOOR=.13
# The TCP site sits 1 cm beyond the fingertips. Letting it go 5 mm below the
# table top leaves the fingertips 5 mm above the surface.
TCP_BELOW_FINGERTIPS=.01;FINGERTIP_CLEARANCE=.005

def floor_height(model):
    """Lowest allowed TCP z: derived from the scene's table so the two can't drift apart."""
    try:table=model.geom('table')
    except KeyError:return DEFAULT_FLOOR
    top=float(table.pos[2]+table.size[2])
    return top-TCP_BELOW_FINGERTIPS+FINGERTIP_CLEARANCE

def robot_signature(model):
    """Cache key covering only what changes reach: robot joints, limits and link offsets.

    Props (table, block) are excluded except the floor height, so moving the
    block around does not force a slow envelope rebuild.
    """
    robot_bodies=[i for i in range(model.nbody) if model.body(i).name in
                  ('base',*[f'link{k}' for k in range(1,8)],'gripper','left','right')]
    joints=[i for i in range(model.njnt) if model.jnt_type[i]!=mujoco.mjtJoint.mjJNT_FREE]
    text=str(len(joints))+str(model.jnt_range[joints].tolist())+str(model.body_pos[robot_bodies].tolist())
    text+=f'floor={floor_height(model):.4f}'+'ray-v3'
    return hashlib.sha256(text.encode()).hexdigest()

def build_envelope(model,subdivisions=2):
    """March outward along ~66 rays from CENTER, solving IK at 2 cm steps.

    Continuation (each step warm-starts from the last solved pose) keeps the
    solver on one reachable IK branch. A ray stops at the first IK failure or
    when it leaves the allowed region (below the table/floor, or inside the
    column around the base). Floor crossings are then refined to the exact
    plane intersection so the envelope bottom lies on the table, not up to
    2 cm above it.
    """
    # Geodesic octahedron directions, including exact cardinal rays.
    points=[np.array(v,float) for v in [(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)]]
    for _ in range(subdivisions):
        hull=ConvexHull(points);edges=set()
        for tri in hull.simplices:
            for a,b in zip(tri,np.roll(tri,1)):edges.add(tuple(sorted((a,b))))
        old=list(points)
        # Edge midpoints pushed back onto the unit sphere.
        for a,b in edges:
            p=old[a]+old[b];points.append(p/np.linalg.norm(p))
    directions=np.array(points)
    floor=floor_height(model)
    config=mink.Configuration(model)
    q=model.qpos0.copy();q[:7]=[0,.6,0,-1.4,0,1.1,0];config.update(q)
    # Position only: orientation cost 0 gives the outer reach boundary.
    task=mink.FrameTask('tcp','site',position_cost=1.,orientation_cost=0.,lm_damping=.01)
    limits=[mink.ConfigurationLimit(model)]
    rotation=mink.SO3.identity()
    def solve(target,iterations=35):
        """Iterate DiffIK toward target; True if the TCP got within 4 mm."""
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
            if p[2]<floor:
                # Refine to the exact floor plane (from the last feasible pose).
                exact=(CENTER[2]-floor)/-direction[2]
                if exact>last and solve(CENTER+direction*exact):last=float(exact)
                break
            # Keep the gripper out of the base column.
            if np.linalg.norm(p[:2])<.16 and p[2]<.46:break
            if not solve(p):break
            last=float(r)
        radii.append(last)
    return dict(center=CENTER.tolist(),directions=directions.tolist(),radii=radii,floor=floor,
                reference='position-only Mink continuation, joint limits + table/base envelope')

class ReachEnvelope:
    """Continuous radial boundary r(direction) interpolated between solved rays."""
    def __init__(self,description):
        self.description=description;self.center=np.array(description['center'])
        self.directions=np.array(description['directions']);self.radii=np.array(description['radii'])
        # Surface triangles define a conservative, continuous radial boundary.
        self.faces=ConvexHull(self.directions).simplices
        self.description['faces']=self.faces.tolist()
        # Each face is the flat triangle through its three solved reach points.
        # Pre-invert its vertex matrix so a ray-face hit is one mat-vec.
        self.vertices=self.directions*self.radii[:,None]
        self.inverses=[]
        for face in self.faces:
            try:self.inverses.append(np.linalg.inv(self.vertices[face].T))
            except np.linalg.LinAlgError:self.inverses.append(None)
    def radius(self,direction):
        """Distance from center to the envelope surface along `direction`.

        Writing direction = V @ w for a face's vertices V, the ray hits that face
        iff all barycentric-like weights w >= 0, at distance 1/sum(w). Taking the
        minimum over hits is conservative where faces overlap.
        """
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
        """Load the cached envelope, rebuilding it (tens of seconds) if the robot changed."""
        path=Path(path)
        signature=robot_signature(model)
        if path.exists():
            desc=json.loads(path.read_text())
            if desc.get('signature')==signature:return cls(desc)
        desc=build_envelope(model);desc['signature']=signature
        path.write_text(json.dumps(desc,indent=2)+'\n');return cls(desc)
