// Trajectory-matched lag estimation (web/tracking-metrics.js).
import test from 'node:test';
import assert from 'node:assert/strict';
import {estimateLag} from '../web/tracking-metrics.js';
const signal=t=>[.35,.02*Math.sin(2*Math.PI*t/1000),.6];
// Guards that a 30 Hz input vs a 60 Hz output delayed 65 ms is measured as 65 +- 5 ms.
test('measures actual trajectory delay rather than message acknowledgement',()=>{
 const input=[],output=[];for(let t=0;t<6000;t+=1000/30)input.push({t,v:signal(t)});
 for(let t=0;t<6000;t+=1000/60)output.push({t,v:signal(t-65)});
 const m=estimateLag(input,output);assert.equal(m.status,'tracking');assert.ok(Math.abs(m.lagMs-65)<=5);
});
// Guards that still input reports 'hold', and a stationary unreachable offset reports 'limited', never a lag.
test('does not invent latency during holds or unreachable tracking',()=>{
 const input=[],still=[],limited=[];
 for(let t=0;t<6000;t+=33){input.push({t,v:[.35,0,.6]});still.push({t,v:[.35,0,.6]});limited.push({t,v:[.7,0,.6]});}
 assert.equal(estimateLag(input,still).status,'hold');assert.equal(estimateLag(input,limited).status,'limited');
});
