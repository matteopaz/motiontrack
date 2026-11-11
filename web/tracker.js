// MediaPipe hand-tracking Web Worker (classic worker, hence importScripts).
// Pipeline position: app.js posts camera VideoFrames here; landmarks go back to
// app.js, which converts them to robot-frame poses (hand-position.js /
// hand-orientation.js) and sends them to the server over the websocket.
// Protocol:
//   in  {type:'init'}                         -> out {type:'ready', delegate:'GPU'|'CPU'}
//   in  {type:'frame', frame, timestamp, sent} -> out {type:'result', landmarks, world, handedness, ms, sent}
//   any exception                              -> out {type:'error', error}
importScripts('/deps/@mediapipe/tasks-vision/vision_bundle.js');
const {FilesetResolver,HandLandmarker}=Vision;
let tracker;
self.onmessage=async({data})=>{
 try{
 if(data.type==='init'){
 const files=await FilesetResolver.forVisionTasks('/deps/@mediapipe/tasks-vision/wasm');
 const options={baseOptions:{modelAssetPath:'/assets/hand_landmarker.task',delegate:'GPU'},runningMode:'VIDEO',numHands:1,minHandDetectionConfidence:.65,minTrackingConfidence:.65};
 let delegate='GPU';
 // Prefer GPU inference; fall back to CPU (WASM) if WebGL init fails.
 try{tracker=await HandLandmarker.createFromOptions(files,options);}
 catch(e){delegate='CPU';options.baseOptions.delegate='CPU';tracker=await HandLandmarker.createFromOptions(files,options);}
 self.postMessage({type:'ready',delegate});return;
 }
 if(data.type==='frame'){
 // `ms` is inference duration; `sent` is echoed so the caller can match
 // results to frame timestamps. The VideoFrame is closed to free GPU memory.
 const t=performance.now(); const result=tracker.detectForVideo(data.frame,data.timestamp);data.frame.close();
 self.postMessage({type:'result',landmarks:result.landmarks,world:result.worldLandmarks,handedness:result.handedness,ms:performance.now()-t,sent:data.sent});
 }
 }catch(e){self.postMessage({type:'error',error:String(e)});}
};
