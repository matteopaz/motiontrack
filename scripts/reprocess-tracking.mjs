// Re-estimate poses from saved landmarks using the same quality gate as the UI.
import fs from 'node:fs';
import path from 'node:path';
import {HandPoseTracker} from '../web/hand-pose.js';

const [folder, output] = process.argv.slice(2);
if (!folder) throw Error('Usage: node scripts/reprocess-tracking.mjs recordings/<session> [output.json]');
const metadata = JSON.parse(fs.readFileSync(path.join(folder, 'metadata.json')));
const {width, height} = metadata.details.camera;
const events = fs.readFileSync(path.join(folder, 'events.jsonl'), 'utf8').split('\n').flatMap(line => {
 if (!line) return [];
 try { return [JSON.parse(line)]; } catch { return []; } // An open file can end mid-write.
}).sort((a, b) => a.browser_ms - b.browser_ms);

const tracker = new HandPoseTracker();
const poses = [];
const commands = [];
let clutch = false, missingSince = null, reportedLoss = false;
for (const event of events) {
 if (event.type === 'input') {
  const command = event.command;
  if (command.type === 'pose' && command.clutch && !clutch) {
   clutch = true;
   const sample = tracker.beginCalibration(event.browser_ms);
   if (sample) commands.push({
    browser_ms:event.browser_ms,
    command:{type:'pose', ...sample.pose, clutch, sent:sample.frame}
   });
  }
  if (command.type === 'release') {
   clutch = false;
   tracker.finishCalibration();
  }
  if (command.type === 'reset') tracker.reset();
 }
 if (event.type !== 'tracking') continue;
 const result = event.browser_ms - event.frame_ms > 90
  ? {status:'STALE FRAME / HOLD', pose:null}
  : tracker.update({...event, sent:event.frame_ms}, width / height);
 const {pose, status} = result;
 poses.push({frame_ms:event.frame_ms, p:pose?.p ?? null, r:pose?.r ?? null, status});
 if (pose) {
  missingSince = null;
  reportedLoss = false;
  commands.push({browser_ms:event.browser_ms, command:{type:'pose', ...pose, clutch, sent:event.frame_ms}});
 } else {
  missingSince ??= event.frame_ms;
  if (!reportedLoss && event.frame_ms - missingSince >= 50) {
   commands.push({browser_ms:event.browser_ms, command:{type:'tracking_lost'}});
   reportedLoss = true;
  }
 }
}
fs.writeFileSync(output ?? path.join(folder, 'reprocessed-poses.json'),
 JSON.stringify(output ? {poses, events:commands} : poses));
console.log(`${poses.filter(p => p.p).length} accepted of ${poses.length} processed frames`);
