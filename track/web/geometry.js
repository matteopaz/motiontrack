// Small vector and rotation toolkit. Vectors are [x, y, z]; quaternions are [x, y, z, w]; matrices are rows.

export const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const scale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
export const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const length = a => Math.hypot(a[0], a[1], a[2]);
export const distance = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
export const normalize = a => scale(a, 1 / length(a));
export const median = values => {
 const sorted = [...values].sort((a, b) => a - b), middle = sorted.length >> 1;
 return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
};

export const apply = (m, v) => [dot(m[0], v), dot(m[1], v), dot(m[2], v)];
export const transpose = m => [0, 1, 2].map(i => [m[0][i], m[1][i], m[2][i]]);
export const multiply = (a, b) => { const t = transpose(b); return a.map(row => t.map(column => dot(row, column))); };

export function matrixFromQuaternion([x, y, z, w]) {
 return [
  [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
 ];
}

export function quaternionFromMatrix(m) {
 const trace = m[0][0] + m[1][1] + m[2][2];
 let q;
 if (trace > 0) {
  const s = 2 * Math.sqrt(trace + 1);
  q = [(m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s, s / 4];
 } else if (m[0][0] > m[1][1] && m[0][0] > m[2][2]) {
  const s = 2 * Math.sqrt(1 + m[0][0] - m[1][1] - m[2][2]);
  q = [s / 4, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s, (m[2][1] - m[1][2]) / s];
 } else if (m[1][1] > m[2][2]) {
  const s = 2 * Math.sqrt(1 + m[1][1] - m[0][0] - m[2][2]);
  q = [(m[0][1] + m[1][0]) / s, s / 4, (m[1][2] + m[2][1]) / s, (m[0][2] - m[2][0]) / s];
 } else {
  const s = 2 * Math.sqrt(1 + m[2][2] - m[0][0] - m[1][1]);
  q = [(m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, s / 4, (m[1][0] - m[0][1]) / s];
 }
 return normalizeQuaternion(q);
}

export const normalizeQuaternion = q => { const n = Math.hypot(...q); return q.map(v => v / n); };
/** The rotation b followed by the rotation a. */
export const compose = (a, b) => [
 a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
 a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
 a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
 a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
];
export const rotate = (q, v) => apply(matrixFromQuaternion(q), v);
/** Angle in radians of the rotation that takes orientation a to orientation b. */
export const angleBetween = (a, b) => 2 * Math.acos(Math.min(1, Math.abs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3])));

export function slerp(a, b, t) {
 let cosine = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
 const sign = cosine < 0 ? -1 : 1;
 cosine *= sign;
 if (cosine > .9995) return normalizeQuaternion(a.map((v, i) => v + t * (sign * b[i] - v)));
 const angle = Math.acos(cosine), sine = Math.sin(angle);
 const wa = Math.sin((1 - t) * angle) / sine, wb = sign * Math.sin(t * angle) / sine;
 return a.map((v, i) => wa * v + wb * b[i]);
}
