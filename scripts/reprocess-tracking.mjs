// Re-estimate hand poses offline with the CURRENT mapping, without camera access.
// Reads raw landmarks from `tracking` events in events.jsonl, runs the same
// handPosition / palmOrientation code as the live page, and writes
// reprocessed-poses.json: [{frame_ms, p:[x,y,z] m robot frame|null, r:quaternion [x,y,z,w]|null}].
import fs from 'node:fs';
import path from 'node:path';
import {palmOrientation} from '../web/hand-orientation.js';
import {handPosition} from '../web/hand-position.js';
const folder=process.argv[2];if(!folder)throw Error('Usage: node scripts/reprocess-tracking.mjs recordings/<session>');
const metadata=JSON.parse(fs.readFileSync(path.join(folder,'metadata.json')));
// Recorded camera width/height give the aspect ratio used by the projection fit.
const settings=metadata.details.camera,aspect=settings.width/settings.height;
const events=fs.readFileSync(path.join(folder,'events.jsonl'),'utf8').trim().split('\n').filter(Boolean).map(JSON.parse);
const poses=[];
for(const event of events){
 if(event.type!=='tracking')continue;
 const l=event.landmarks?.[0],w=event.world?.[0],side=event.handedness?.[0]?.[0]?.categoryName;
 if(!l||!w)continue;
 const p=handPosition(l,w,aspect),r=palmOrientation(w,side);
 poses.push({frame_ms:event.frame_ms,p,r:r?.toArray()??null});
}
const output=path.join(folder,'reprocessed-poses.json');fs.writeFileSync(output,JSON.stringify(poses));console.log(`${poses.length} frames -> ${output}`);
