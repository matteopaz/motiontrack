// Offline lag estimation from a recording's robot-state samples.
// Usage: node scripts/replay_latency.mjs recordings/<session-id>
// Replays estimateLag (web/tracking-metrics.js) every 500 ms of browser time
// for: raw input -> filtered target (filter_and_processing), raw input ->
// recorded TCP (actual_fk), and, if replay.json exists, raw input -> replayed
// TCP. Writes p50/p95 lag (ms) to replay-latency.json.
import fs from 'node:fs';
import path from 'node:path';
import {estimateLag} from '../web/tracking-metrics.js';
const folder=process.argv[2];if(!folder)throw Error('Session path required');
const events=fs.readFileSync(path.join(folder,'events.jsonl'),'utf8').trim().split('\n').flatMap(l=>{try{return [JSON.parse(l)];}catch{return [];}});
const input=[],filtered=[],actual=[];let stamp=0;
// One raw input per distinct camera frame; outputs only while control is active.
for(const e of events){if(e.type!=='robot')continue;const s=e.state;if(!s.input_frame_ms)continue;if(s.input_frame_ms!==stamp){stamp=s.input_frame_ms;input.push({t:stamp,v:s.raw_target});}if(s.control_active){filtered.push({t:e.browser_ms,v:s.target});actual.push({t:e.browser_ms,v:s.tcp});}}
/** Lag percentiles of `rows` vs raw input, evaluated on growing prefixes after a 3 s warm-up. */
function summary(rows){const output=[];for(let t=rows[0]?.t+3000;t<rows.at(-1)?.t;t+=500){const result=estimateLag(input.filter(p=>p.t<=t),rows.filter(p=>p.t<=t));if(result.status==='tracking')output.push(result.lagMs);}output.sort((a,b)=>a-b);return {samples:output.length,p50_ms:output[Math.floor(output.length*.5)]??null,p95_ms:output[Math.floor(output.length*.95)]??null};}
const report={filter_and_processing:summary(filtered),actual_fk:summary(actual)};
if(fs.existsSync(path.join(folder,'replay.json'))){const replay=JSON.parse(fs.readFileSync(path.join(folder,'replay.json'))).filter(p=>p.enabled);report.replayed_fk=summary(replay.map(p=>({t:p.browser_ms,v:p.tcp})));}
console.log(JSON.stringify(report,null,2));fs.writeFileSync(path.join(folder,'replay-latency.json'),JSON.stringify(report,null,2));
