"""Short tracking-noise filters; dynamics and jaw hysteresis stay independent."""
import numpy as np
from scipy.spatial.transform import Rotation

class PoseFilter:
    """Speed-adaptive One Euro filtering, using proper SO(3) rotation increments.

    Low cutoff at rest; deliberate motion raises cutoff to avoid fixed-filter
    delay. Derivatives are taken from raw samples, then low-pass filtered.
    Reference: Casiez et al., CHI 2012, https://gery.casiez.net/1euro/
    """
    def __init__(self,min_cutoff=.3,beta=200.,derivative_cutoff=3.):
        self.min_cutoff=min_cutoff;self.beta=beta;self.derivative_cutoff=derivative_cutoff
        self.position=None;self.rotation=None;self.time=None
        self.raw_position=None;self.raw_rotation=None;self.held_position=None;self.held_rotation=None
        self.derivative=np.zeros(3);self.angular_derivative=np.zeros(3)
        self.velocity=np.zeros(3);self.angular_velocity=np.zeros(3)
        self.energy=0.;self.angular_energy=0.;self.motion_confidence=0.;self.angular_confidence=0.
        self.axis_confidence=np.zeros(3);self.angular_axis_confidence=np.zeros(3)
    @staticmethod
    def alpha(cutoff,dt):return 1/(1+1/(2*np.pi*cutoff*dt))
    def update(self,position,rotation,now):
        position=np.asarray(position,float);rotation=np.asarray(rotation,float)
        dt=now-self.time if self.time is not None else 0.
        if self.position is None or dt<=0 or dt>.2:
            self.position=position.copy();self.rotation=rotation.copy()
            self.derivative[:]=0;self.angular_derivative[:]=0;self.velocity[:]=0;self.angular_velocity[:]=0
            self.energy=0.;self.angular_energy=0.;self.motion_confidence=0.;self.angular_confidence=0.
            self.axis_confidence[:]=0;self.angular_axis_confidence[:]=0
        else:
            derivative_alpha=self.alpha(self.derivative_cutoff,dt)
            raw_velocity=(position-self.raw_position)/dt
            self.derivative+=derivative_alpha*(raw_velocity-self.derivative)
            self.energy+=derivative_alpha*(np.linalg.norm(raw_velocity)-self.energy)
            coherence=np.linalg.norm(self.derivative)/max(self.energy,1e-9)
            self.motion_confidence=float(np.clip((coherence-.65)/.25,0,1))
            self.axis_confidence=np.full(3,self.motion_confidence)
            raw_turn=Rotation.from_matrix(rotation@self.raw_rotation.T).as_rotvec()/dt
            self.angular_derivative+=derivative_alpha*(raw_turn-self.angular_derivative)
            self.angular_energy+=derivative_alpha*(np.linalg.norm(raw_turn)-self.angular_energy)
            self.angular_confidence=float(np.clip((np.linalg.norm(self.angular_derivative)/max(self.angular_energy,1e-9)-.65)/.25,0,1))
            self.angular_axis_confidence=np.full(3,self.angular_confidence)
            linear_alpha=self.alpha(self.min_cutoff+self.beta*np.linalg.norm(self.derivative)*self.motion_confidence,dt)
            angular_alpha=self.alpha(.7+12*np.linalg.norm(self.angular_derivative)*self.angular_confidence,dt)
            old_position=self.position.copy();old_rotation=self.rotation.copy()
            self.position+=linear_alpha*(position-self.position)
            turn=Rotation.from_matrix(rotation@self.rotation.T).as_rotvec()
            self.rotation=Rotation.from_rotvec(angular_alpha*turn).as_matrix()@self.rotation
            velocity_alpha=self.alpha(8.,dt)
            self.velocity+=velocity_alpha*((self.position-old_position)/dt-self.velocity)
            filtered_turn=Rotation.from_matrix(self.rotation@old_rotation.T).as_rotvec()/dt
            self.angular_velocity+=velocity_alpha*(filtered_turn-self.angular_velocity)
        self.raw_position=position.copy();self.raw_rotation=rotation.copy();self.time=now
        if self.held_position is None or dt<=0 or dt>.2:
            self.held_position=self.position.copy();self.held_rotation=self.rotation.copy()
        if self.motion_confidence>.4 or np.linalg.norm(self.position-self.held_position)>.001:
            self.held_position=self.position.copy()
        if self.angular_confidence>.4 or Rotation.from_matrix(self.rotation@self.held_rotation.T).magnitude()>np.deg2rad(.25):
            self.held_rotation=self.rotation.copy()
        return self.held_position.copy(),self.held_rotation.copy()

class GripperFilter:
    def __init__(self):
        self.smoothed=0.;self.held=0.;self.position=0.
        self.previous_raw=0.;self.derivative=0.;self.energy=0.
    def update(self,openness,dt):
        openness=float(np.clip(openness,0,1))
        derivative=(openness-self.previous_raw)/dt;self.previous_raw=openness
        alpha=1-np.exp(-dt/.05)
        self.derivative+=alpha*(derivative-self.derivative);self.energy+=alpha*(abs(derivative)-self.energy)
        coherence=abs(self.derivative)/max(self.energy,1e-9)
        confidence=float(np.clip((coherence-.8)/.2,0,1))
        tau=.06*(1-confidence)+.01*confidence
        deadband=.03*(1-confidence)+.01*confidence
        self.smoothed+=(1-np.exp(-dt/tau))*(openness-self.smoothed)
        # Schmitt-style tracking deadband AFTER filtering suppresses chatter
        # without turning the continuous opening command into a binary gesture.
        if abs(self.smoothed-self.held)>deadband:self.held=self.smoothed
        if openness<=.01 and self.smoothed<.03:self.held=0.
        if openness>=.99 and self.smoothed>.97:self.held=1.
        target=self.held*.025
        self.position+=np.clip(target-self.position,-.08*dt,.08*dt)
        return self.position
