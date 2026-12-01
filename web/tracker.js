importScripts('/deps/@mediapipe/tasks-vision/vision_bundle.js');
const {FilesetResolver,HandLandmarker} = Vision;
let tracker;

self.onmessage = async ({data}) => {
 const start = performance.now();
 try {
  if (data.type === 'init') {
   const files = await FilesetResolver.forVisionTasks('/deps/@mediapipe/tasks-vision/wasm');
   const options = {
    baseOptions:{modelAssetPath:'/assets/hand_landmarker.task', delegate:'GPU'},
    // Retain a candidate through ordinary frame-to-frame motion. The stereo
    // estimator independently checks identity, palm shape, depth and reprojection.
    runningMode:'VIDEO', numHands:1, minHandDetectionConfidence:.65, minTrackingConfidence:.65,
    minHandPresenceConfidence:data.stereo ? .65 : .5
   };
   let delegate = 'GPU';
   try {
    tracker = await HandLandmarker.createFromOptions(files, options);
   } catch (error) {
    delegate = 'CPU';
    options.baseOptions.delegate = 'CPU';
    tracker = await HandLandmarker.createFromOptions(files, options);
   }
   self.postMessage({type:'ready', delegate});
  }
  if (data.type === 'frame') {
   const result = tracker.detectForVideo(data.frame, data.timestamp);
   self.postMessage({type:'result', landmarks:result.landmarks, world:result.worldLandmarks,
    handedness:result.handedness, ms:performance.now()-start, sent:data.sent, generation:data.generation, videoTime:data.videoTime});
  }
 } catch (error) {
  self.postMessage({type:'error', error:String(error), generation:data.generation,
   sent:data.sent, videoTime:data.videoTime, ms:performance.now()-start});
 } finally {
  data.frame?.close();
 }
};
