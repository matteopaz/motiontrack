// The 1-euro filter (Casiez, Roussel and Vogel, 2012): a low-pass whose cut-off rises with speed, so a still
// hand is steady and a moving hand is not delayed. One for positions, one for orientations.
import {angleBetween, slerp, sub, length} from './geometry.js';

const blend = (cutoff, dt) => 1 / (1 + 1 / (2 * Math.PI * cutoff * dt));

export class PositionFilter {
 /** minCutoff in Hz when still; beta in Hz per (m/s) of speed. */
 constructor(minCutoff = 1.5, beta = 25, speedCutoff = 1) {
  Object.assign(this, {minCutoff, beta, speedCutoff, value: null, velocity: [0, 0, 0], time: null});
 }

 reset() { this.value = null; }

 /** `time` in seconds. Returns the filtered position. */
 update(position, time) {
  const dt = this.value && time - this.time;
  this.time = time;
  if (!(dt > 0 && dt < .5)) {
   this.velocity = [0, 0, 0];
   return this.value = [...position];
  }
  const raw = sub(position, this.value).map(v => v / dt);
  const a = blend(this.speedCutoff, dt);
  this.velocity = this.velocity.map((v, i) => v + a * (raw[i] - v));
  const b = blend(this.minCutoff + this.beta * length(this.velocity), dt);
  return this.value = this.value.map((v, i) => v + b * (position[i] - v));
 }
}

export class RotationFilter {
 /** minCutoff in Hz when still; beta in Hz per (rad/s) of turning. */
 constructor(minCutoff = 1.5, beta = 2.5, speedCutoff = 1) {
  Object.assign(this, {minCutoff, beta, speedCutoff, value: null, speed: 0, time: null});
 }

 reset() { this.value = null; }

 update(q, time) {
  const dt = this.value && time - this.time;
  this.time = time;
  if (!(dt > 0 && dt < .5)) {
   this.speed = 0;
   return this.value = [...q];
  }
  this.speed += blend(this.speedCutoff, dt) * (angleBetween(this.value, q) / dt - this.speed);
  return this.value = slerp(this.value, q, blend(this.minCutoff + this.beta * this.speed, dt));
 }
}
