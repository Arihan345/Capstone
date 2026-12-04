// A9: robust decision frontier. For 12 pairs x 7 hazard weights, plan the climate-robust route and score it on all six rainfall scenarios.
const fs=require('fs');const live=JSON.parse(fs.readFileSync('/home/claude/cap/site/live_data.json'));
const D=JSON.parse(fs.readFileSync('/home/claude/cap/site/console_data.json'));
const SC=D.scenarios.map(s=>({name:s.name,delta:s.delta}));
(async()=>{const LC=require('/home/claude/cap/a4/live_router.js');await LC.init(live);const G=LC.grid();
 let seed=12345;const rnd=()=>{seed=(seed*1664525+1013904223)>>>0;return seed/4294967296};
 const pairs=[];let tries=0;while(pairs.length<12&&tries++<5000){const a=[G.x0+rnd()*G.w*G.res,G.y0-rnd()*G.h*G.res],b=[G.x0+rnd()*G.w*G.res,G.y0-rnd()*G.h*G.res];
  const d=Math.hypot(a[0]-b[0],a[1]-b[1]);if(d<7000||d>16000)continue;if(!LC.inside(a[0],a[1])||!LC.inside(b[0],b[1]))continue;pairs.push([a,b])}
 const HWS=[0,1,3,10,30,100];const out={pairs:pairs.length,hw:HWS,scen:SC.map(s=>s.name),rows:[]};
 LC.setRobust(Math.max(...SC.map(s=>s.delta)));
 pairs.forEach((pr,pi)=>{HWS.forEach(hw=>{LC.setHW(hw);const r=LC.plan('Climate-robust',pr[0],pr[1],0,60);if(!r)return;
   const sc=SC.map(s=>{const e=LC.evaluate(r.pts,s.delta);return {hz:e.hz_km,cost:e.cost.total}});
   out.rows.push({pair:pi,hw:hw,len:r.metrics.length_km,sc:sc})})});
 fs.writeFileSync('/home/claude/cap/a9/robust_raw.json',JSON.stringify(out));console.log('pairs',pairs.length,'rows',out.rows.length)})()
