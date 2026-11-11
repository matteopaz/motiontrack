"""Feasible arm-only IK bounds, with bounded numerical recovery.

Pipeline position: control.Controller.step() builds a Mink FrameTask for the
TCP each 5 ms physics tick and calls RobustIK.solve() to get the seven arm
joint velocities (rad/s) that are then sent to MuJoCo's velocity actuators.
Joints 0-6 are the iiwa arm; DOFs 7+ are the separately controlled gripper.
"""
import numpy as np
import mink
from qpsolvers.exceptions import SolverError
from scipy.linalg import cholesky,solve_triangular
from scipy.optimize import lsq_linear

class ArmBounds(mink.Limit):
    """Brake before joint stops; recover soft-physics overshoot at bounded speed.

    Unlike a one-step position correction intersected with a velocity limit,
    these bounds remain feasible when actual q is already beyond a stop.
    The gripper is controlled separately and has no rows in this constraint.

    Parameters (all per arm joint): `lower`/`upper` are the joint range shrunk
    by a 0.03 rad margin; `velocity` is the 1.5 rad/s speed cap; `braking` is
    the assumed deceleration (6 rad/s^2) used to derive the stopping curve;
    `recovery` is the max inward speed (0.3 rad/s) demanded after overshoot.
    """
    def __init__(self,model):
        # Selects the 7 arm DOFs out of the full nv-dimensional tangent vector.
        self.model=model;self.projection=np.eye(model.nv)[:7]
        self.lower=model.jnt_range[:7,0]+.03;self.upper=model.jnt_range[:7,1]-.03
        self.velocity=1.5;self.braking=6.;self.recovery=.3
    def velocities(self,q,dt):
        """Return (lower, upper) arm joint-velocity bounds in rad/s for config q.

        `q` may be the full qpos (only the first 7 entries are used); `dt` is
        the control step in seconds. lower <= upper always holds.
        """
        # Signed distance (rad) to each stop; negative means already past it.
        q=np.asarray(q)[:7];below=q-self.lower;above=self.upper-q
        def approach(distance):
            # Max speed toward a stop `distance` rad away. sqrt(2*a*d) is the
            # speed from which constant deceleration a just stops at the stop
            # (v^2 = 2*a*d), so the arm can always brake in time. The 0.8*d/dt
            # term additionally forbids covering more than 80% of the remaining
            # gap in a single step, so discrete steps never jump past the stop.
            return np.minimum(self.velocity,np.minimum(np.sqrt(2*self.braking*np.maximum(distance,0)),.8*np.maximum(distance,0)/dt))
        lower=-approach(below);upper=approach(above)
        low_out=below<0;high_out=above<0
        # Past a stop: require a small *inward* velocity (positive lower bound /
        # negative upper bound) capped at `recovery`, rather than a full one-step
        # correction, so the box stays non-empty and within the speed cap.
        lower[low_out]=np.minimum(self.recovery,-.8*below[low_out]/dt)
        upper[high_out]=-np.minimum(self.recovery,-.8*above[high_out]/dt)
        return lower,upper
    def compute_qp_inequalities(self,configuration,dt):
        """Mink Limit hook: express the velocity box as G*dq <= h on dq = v*dt."""
        lower,upper=self.velocities(configuration.q,dt)
        # [P; -P] dq <= [upper; -lower] * dt  <=>  lower*dt <= P dq <= upper*dt.
        return mink.Constraint(G=np.vstack([self.projection,-self.projection]),h=np.r_[upper,-lower]*dt)

class RobustIK:
    """Differential IK that never latches control off on a numerical failure.

    Tries DAQP via Mink first, then the same objective as a SciPy bounded
    least-squares problem, then a bounded zero-velocity hold. `status` records
    which path produced the last command ('QP', 'bounded fallback',
    'bounded hold / retry'); `failures` counts primary-solver failures and
    `last_error` keeps the most recent exception message for the HUD.
    """
    # Levenberg-Marquardt style regularization added to the QP Hessian.
    damping=1e-4
    def __init__(self,model):
        self.bounds=ArmBounds(model)
        # Gripper DOFs (7..nv-1) are held fixed in the arm solve.
        self.freeze=mink.DofFreezingTask(model,list(range(7,model.nv)))
        self.status='QP';self.failures=0;self.last_error=None
    def solve(self,configuration,task,dt):
        """Return 7 arm joint velocities (rad/s) tracking `task` over `dt` seconds.

        The result is always finite and inside ArmBounds.velocities().
        """
        lower,upper=self.bounds.velocities(configuration.q,dt)
        try:
            velocity=mink.solve_ik(configuration,[task],dt,solver='daqp',damping=self.damping,limits=[self.bounds],constraints=[self.freeze],primal_tol=1e-10,dual_tol=1e-9,iter_limit=500)
            if not np.all(np.isfinite(velocity)):raise FloatingPointError('Non-finite QP result')
            # Check actual bounds rather than trusting a solver status flag.
            if np.any(velocity[:7]<lower-1e-5) or np.any(velocity[:7]>upper+1e-5):raise FloatingPointError('QP result violated arm bounds')
            self.status='QP';return np.clip(velocity[:7],lower,upper)
        except (mink.NoSolutionFound,SolverError,np.linalg.LinAlgError,FloatingPointError) as exc:
            self.failures+=1;self.last_error=str(exc)
        try:
            # Same Mink objective, reduced to the seven actuated arm DOFs.
            # Cholesky converts the regularized box QP into bounded least squares.
            # Mink's objective is 1/2 dq'H dq + c'dq. With H = L L' (H is SPD
            # thanks to the damping term), 1/2||L'dq - b||^2 expands to
            # 1/2 dq'H dq - b'L'dq + const, which equals the QP objective when
            # L b = -c. So solving that triangular system for b turns the box-
            # constrained QP into lsq_linear(A=L', b) with the same box on dq.
            objective=task.compute_qp_objective(configuration)
            H=objective.H[:7,:7]+self.damping*np.eye(7);c=objective.c[:7]
            L=cholesky(H,lower=True)
            b=solve_triangular(L,-c,lower=True)
            # The decision variable is the displacement dq = v*dt, so the
            # velocity bounds are scaled by dt here and divided back out below.
            result=lsq_linear(L.T,b,bounds=(lower*dt,upper*dt),method='bvls',tol=1e-10,max_iter=100)
            if not result.success or not np.all(np.isfinite(result.x)):raise FloatingPointError('Bounded fallback did not converge')
            self.status='bounded fallback'
            return np.clip(result.x/dt,lower,upper)
        except (ValueError,np.linalg.LinAlgError,FloatingPointError):
            # One bad numerical step never latches control off or reuses stale
            # outgoing velocity. Retry on the next tick, within the same bounds.
            # Clipping zero into the box yields the minimal inward recovery
            # speed when a joint is already beyond its stop.
            self.status='bounded hold / retry'
            return np.clip(np.zeros(7),lower,upper)
