"""Tracking-noise filters for the hand target, and the binary gripper state.

PoseFilter smooths the mapped hand pose before the controller sees it.
GripperFilter turns the continuous finger-extension estimate into a binary
open/closed jaw command. The two are independent so jaw decisions never add
lag to arm motion, or the reverse.
"""
import numpy as np
from scipy.spatial.transform import Rotation

class PoseFilter:
    """Speed-adaptive One Euro filtering, using proper SO(3) rotation increments.

    Low cutoff at rest; deliberate motion raises cutoff to avoid fixed-filter
    delay. Derivatives are taken from raw samples, then low-pass filtered.
    Reference: Casiez et al., CHI 2012, https://gery.casiez.net/1euro/

    Two extensions on top of the 1-euro filter:

    * Motion coherence gating. ``|mean velocity| / mean |velocity|`` is near 1
      for a deliberate sweep and near 0 for jitter that flips direction every
      frame. Only coherent motion raises the cutoff and feeds velocity forward,
      so noise cannot open the filter up.
    * Resting deadbands (1 mm, 0.25 deg). While the hand is still, the output
      is held until it moves past the band, which removes residual sub-mm
      shimmer from the arm.

    update() takes one camera sample (position in m, 3x3 rotation, time in s)
    and returns the filtered (position, rotation). ``velocity`` and
    ``angular_velocity`` hold the filtered output rates used as feedforward.
    """
    def __init__(self,min_cutoff=.3,beta=200.,derivative_cutoff=3.):
        # min_cutoff [Hz] at rest; beta raises cutoff per m/s of coherent speed.
        self.min_cutoff=min_cutoff;self.beta=beta;self.derivative_cutoff=derivative_cutoff
        self.position=None;self.rotation=None;self.time=None
        self.raw_position=None;self.raw_rotation=None;self.held_position=None;self.held_rotation=None
        self.derivative=np.zeros(3);self.angular_derivative=np.zeros(3)
        self.velocity=np.zeros(3);self.angular_velocity=np.zeros(3)
        self.energy=0.;self.angular_energy=0.;self.motion_confidence=0.;self.angular_confidence=0.
        self.axis_confidence=np.zeros(3);self.angular_axis_confidence=np.zeros(3)
    @staticmethod
    def alpha(cutoff,dt):
        """Exponential-smoothing gain for a first-order low-pass at `cutoff` Hz."""
        return 1/(1+1/(2*np.pi*cutoff*dt))
    def update(self,position,rotation,now):
        position=np.asarray(position,float);rotation=np.asarray(rotation,float)
        dt=now-self.time if self.time is not None else 0.
        if self.position is None or dt<=0 or dt>.2:
            # First sample, or a tracking gap >200 ms: restart at the raw pose
            # instead of slowly sliding from a stale one.
            self.position=position.copy();self.rotation=rotation.copy()
            self.derivative[:]=0;self.angular_derivative[:]=0;self.velocity[:]=0;self.angular_velocity[:]=0
            self.energy=0.;self.angular_energy=0.;self.motion_confidence=0.;self.angular_confidence=0.
            self.axis_confidence[:]=0;self.angular_axis_confidence[:]=0
        else:
            derivative_alpha=self.alpha(self.derivative_cutoff,dt)
            # Raw velocity, then its low-passed mean (derivative) and mean
            # magnitude (energy). Their ratio is the coherence score.
            raw_velocity=(position-self.raw_position)/dt
            self.derivative+=derivative_alpha*(raw_velocity-self.derivative)
            self.energy+=derivative_alpha*(np.linalg.norm(raw_velocity)-self.energy)
            coherence=np.linalg.norm(self.derivative)/max(self.energy,1e-9)
            # Map coherence 0.65..0.9 to confidence 0..1.
            self.motion_confidence=float(np.clip((coherence-.65)/.25,0,1))
            self.axis_confidence=np.full(3,self.motion_confidence)
            # Same coherence test for rotation, using body-frame rotation vectors.
            raw_turn=Rotation.from_matrix(rotation@self.raw_rotation.T).as_rotvec()/dt
            self.angular_derivative+=derivative_alpha*(raw_turn-self.angular_derivative)
            self.angular_energy+=derivative_alpha*(np.linalg.norm(raw_turn)-self.angular_energy)
            self.angular_confidence=float(np.clip((np.linalg.norm(self.angular_derivative)/max(self.angular_energy,1e-9)-.65)/.25,0,1))
            self.angular_axis_confidence=np.full(3,self.angular_confidence)
            # One Euro: cutoff = min_cutoff + beta * speed, with speed gated by confidence.
            linear_alpha=self.alpha(self.min_cutoff+self.beta*np.linalg.norm(self.derivative)*self.motion_confidence,dt)
            angular_alpha=self.alpha(.7+12*np.linalg.norm(self.angular_derivative)*self.angular_confidence,dt)
            old_position=self.position.copy();old_rotation=self.rotation.copy()
            self.position+=linear_alpha*(position-self.position)
            # Rotations are blended on SO(3): scale the relative rotation vector,
            # which always takes the short way round (no ±180° wrap glitches).
            turn=Rotation.from_matrix(rotation@self.rotation.T).as_rotvec()
            self.rotation=Rotation.from_rotvec(angular_alpha*turn).as_matrix()@self.rotation
            # Output-rate estimates (8 Hz low-pass) for controller feedforward.
            velocity_alpha=self.alpha(8.,dt)
            self.velocity+=velocity_alpha*((self.position-old_position)/dt-self.velocity)
            filtered_turn=Rotation.from_matrix(self.rotation@old_rotation.T).as_rotvec()/dt
            self.angular_velocity+=velocity_alpha*(filtered_turn-self.angular_velocity)
        self.raw_position=position.copy();self.raw_rotation=rotation.copy();self.time=now
        # Resting deadband: hold the last output unless the hand is moving
        # deliberately or has drifted past the band.
        if self.held_position is None or dt<=0 or dt>.2:
            self.held_position=self.position.copy();self.held_rotation=self.rotation.copy()
        if self.motion_confidence>.4 or np.linalg.norm(self.position-self.held_position)>.001:
            self.held_position=self.position.copy()
        if self.angular_confidence>.4 or Rotation.from_matrix(self.rotation@self.held_rotation.T).magnitude()>np.deg2rad(.25):
            self.held_rotation=self.rotation.copy()
        return self.held_position.copy(),self.held_rotation.copy()

class GripperFilter:
    """Binary jaw state: open palm -> jaws open, fist -> jaws closed.

    Input is the browser's finger-extension score per camera frame (1 = all
    four fingers straight, 0 = fully curled). Two mechanisms stop chatter:

    * Hysteresis. Close only below CLOSE_BELOW and open only above
      OPEN_ABOVE. Anything in between keeps the current state, so a
      half-curled or noisy hand never toggles the jaws.
    * Confirmation. A new state must appear on CONFIRM_FRAMES consecutive
      camera samples. One mis-tracked frame cannot drop a held block. At
      30 fps this costs one frame (33 ms) of latency.

    Counting is per camera sample (classify()), not per 5 ms control tick,
    because the controller sees each sample ~7 times. The jaw setpoint then
    moves to the endpoint at SPEED m/s in update() (a 25 ms stroke), which
    softens contact without adding much to the ~20 ms jaw servo lag.
    """
    OPEN_ABOVE=.65;CLOSE_BELOW=.35;CONFIRM_FRAMES=2
    OPEN_POSITION=.025;CLOSED_POSITION=0.;SPEED=1.
    def __init__(self):
        # Start open: the safe default for approaching an object.
        self.closed=False;self.pending=0
        # Current jaw setpoint (m per jaw) sent to the position actuators.
        self.position=0.
    @property
    def held(self):
        """1.0 if the command is open, 0.0 if closed (kept for telemetry/replay)."""
        return 0. if self.closed else 1.
    def classify(self,openness):
        """Feed one camera sample. Returns the (possibly updated) closed flag."""
        openness=float(np.clip(openness,0,1))
        wants_change=openness>self.OPEN_ABOVE if self.closed else openness<self.CLOSE_BELOW
        self.pending=self.pending+1 if wants_change else 0
        if self.pending>=self.CONFIRM_FRAMES:
            self.closed=not self.closed;self.pending=0
        return self.closed
    def set(self,closed):
        """Force a state (used on resume, and by tests)."""
        self.closed=bool(closed);self.pending=0
    def update(self,dt):
        """Advance the rate-limited jaw setpoint one control tick; returns it in m."""
        target=self.CLOSED_POSITION if self.closed else self.OPEN_POSITION
        self.position+=np.clip(target-self.position,-self.SPEED*dt,self.SPEED*dt)
        return self.position
