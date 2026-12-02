// The hand landmark detector (MediaPipe), in a worker so it never stalls the page.
//
// Its confidence thresholds are low on purpose. In hard views (fingers toward the camera, palm turned away) the
// detector is unsure but often still roughly right, and dropping those frames is what made the hand vanish.
// The fit that follows checks every joint against the depth camera, which is a much better judge of whether a
// detection is usable than the detector's own confidence.
importScripts('/deps/@mediapipe/tasks-vision/vision_bundle.js');
const {FilesetResolver, HandLandmarker} = Vision;
let detector;

self.onmessage = async ({data}) => {
 const start = performance.now();
 try {
  if (data.type === 'init') {
   const files = await FilesetResolver.forVisionTasks('/deps/@mediapipe/tasks-vision/wasm');
   const options = {
    baseOptions: {modelAssetPath: '/assets/hand_landmarker.task', delegate: 'GPU'}, runningMode: 'VIDEO', numHands: 1,
    minHandDetectionConfidence: .4, minHandPresenceConfidence: .3, minTrackingConfidence: .3,
   };
   try {
    detector = await HandLandmarker.createFromOptions(files, options);
   } catch {
    options.baseOptions.delegate = 'CPU';
    detector = await HandLandmarker.createFromOptions(files, options);
   }
   self.postMessage({type: 'ready', delegate: options.baseOptions.delegate});
  }
  if (data.type === 'frame') {
   const result = detector.detectForVideo(data.frame, data.timestamp);
   self.postMessage({type: 'result', landmarks: result.landmarks, handedness: result.handedness, ms: performance.now() - start});
  }
 } catch (error) {
  self.postMessage({type: 'error', error: String(error), ms: performance.now() - start});
 } finally {
  data.frame?.close();
 }
};
