"""Feasible arm-only IK bounds, with bounded numerical recovery."""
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
    """
    def __init__(self,model):
        self.model=model;self.projection=np.eye(model.nv)[:7]
        self.lower=model.jnt_range[:7,0]+.03;self.upper=model.jnt_range[:7,1]-.03
        self.velocity=1.5;self.braking=6.;self.recovery=.3
    def velocities(self,q,dt):
        q=np.asarray(q)[:7];below=q-self.lower;above=self.upper-q
        def approach(distance):
            return np.minimum(self.velocity,np.minimum(np.sqrt(2*self.braking*np.maximum(distance,0)),.8*np.maximum(distance,0)/dt))
        lower=-approach(below);upper=approach(above)
        low_out=below<0;high_out=above<0
        lower[low_out]=np.minimum(self.recovery,-.8*below[low_out]/dt)
        upper[high_out]=-np.minimum(self.recovery,-.8*above[high_out]/dt)
        return lower,upper
    def compute_qp_inequalities(self,configuration,dt):
        lower,upper=self.velocities(configuration.q,dt)
        return mink.Constraint(G=np.vstack([self.projection,-self.projection]),h=np.r_[upper,-lower]*dt)

class RobustIK:
    damping=1e-4
    def __init__(self,model):
        self.bounds=ArmBounds(model)
        self.freeze=mink.DofFreezingTask(model,list(range(7,model.nv)))
        self.status='QP';self.failures=0;self.last_error=None
    def solve(self,configuration,task,dt):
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
            objective=task.compute_qp_objective(configuration)
            H=objective.H[:7,:7]+self.damping*np.eye(7);c=objective.c[:7]
            L=cholesky(H,lower=True)
            b=solve_triangular(L,-c,lower=True)
            result=lsq_linear(L.T,b,bounds=(lower*dt,upper*dt),method='bvls',tol=1e-10,max_iter=100)
            if not result.success or not np.all(np.isfinite(result.x)):raise FloatingPointError('Bounded fallback did not converge')
            self.status='bounded fallback'
            return np.clip(result.x/dt,lower,upper)
        except (ValueError,np.linalg.LinAlgError,FloatingPointError):
            # One bad numerical step never latches control off or reuses stale
            # outgoing velocity. Retry on the next tick, within the same bounds.
            self.status='bounded hold / retry'
            return np.clip(np.zeros(7),lower,upper)
