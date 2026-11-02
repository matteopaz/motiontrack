importScripts('/deps/@mediapipe/tasks-vision/vision_bundle.js');
const {FilesetResolver,HandLandmarker}=Vision;
let tracker;
self.onmessage=async({data})=>{
 try{
 if(data.type==='init'){
 const files=await FilesetResolver.forVisionTasks('/deps/@mediapipe/tasks-vision/wasm');
 const options={baseOptions:{modelAssetPath:'/assets/hand_landmarker.task',delegate:'GPU'},runningMode:'VIDEO',numHands:1,minHandDetectionConfidence:.65,minTrackingConfidence:.65};
 let delegate='GPU';
 try{tracker=await HandLandmarker.createFromOptions(files,options);}
 catch(e){delegate='CPU';options.baseOptions.delegate='CPU';tracker=await HandLandmarker.createFromOptions(files,options);}
 self.postMessage({type:'ready',delegate});return;
 }
 if(data.type==='frame'){
 const t=performance.now(); const result=tracker.detectForVideo(data.frame,data.timestamp);data.frame.close();
 self.postMessage({type:'result',landmarks:result.landmarks,world:result.worldLandmarks,handedness:result.handedness,ms:performance.now()-t,sent:data.sent});
 }
 }catch(e){self.postMessage({type:'error',error:String(e)});}
};
