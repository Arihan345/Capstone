/* Himachal tab: one continuous 340 m grid of the whole state, routed in the browser, shown in 2D and 3D.
   Data: data/hp.json (a11/a11_hp_grid.py). Costs here are screening proxies, not the A2 lifecycle model. */
(function(){
'use strict';
var $=function(id){return document.getElementById(id)};
var TOWNS=[['Shimla',77.1734,31.1048],['Kangra',76.2691,32.0998],['Dharamshala',76.3234,32.2190],['Palampur',76.5363,32.1109],['Manali',77.1892,32.2432],['Kullu',77.1089,31.9592],['Mandi',76.9320,31.7088],['Bilaspur',76.7600,31.3390],['Hamirpur',76.5213,31.6862],['Una',76.2708,31.4685],['Solan',77.0967,30.9045],['Nahan',77.2958,30.5595],['Paonta Sahib',77.6249,30.4367],['Chamba',76.1258,32.5534],['Bharmour',76.5340,32.4420],['Keylong',77.0330,32.5700],['Sissu',77.1320,32.4730],['Kaza',78.0720,32.2260],['Tabo',78.3870,32.0930],['Reckong Peo',78.2740,31.5380],['Kalpa',78.2580,31.5340],['Chitkul',78.4360,31.3500],['Rampur',77.6370,31.4520],['Sarahan',77.7970,31.5110],['Rohru',77.7500,31.2040],['Narkanda',77.4580,31.2650],['Theog',77.3550,31.1230],['Sundernagar',76.8830,31.5333],['Jogindernagar',76.7920,31.9890],['Nalagarh',76.7230,31.0420],['Arki',76.9670,31.1530],['Kasauli',76.9650,30.9010],['Baddi',76.7914,30.9578],['Rajgarh',77.3260,30.8660],['Kufri',77.2650,31.0970],['Banjar',77.3450,31.6350],['Bhuntar',77.1550,31.8800],['Nurpur',75.8830,32.3010],['Dalhousie',75.9710,32.5373]];
var METHODS=[{id:'short',name:'Shortest',col:'#8a98a3'},{id:'learn',name:'Follows existing roads',col:'#e0a030'},{id:'bal',name:'Chosen route (your weights)',col:'#12a3b4'}];
/* route generators: each A* run weights the terrain differently; the six objectives then score every route and a weighted choice picks one */
var CANDS=[
 {id:'c_short',w:{roads:0,haz:0,tree:0,river:.3,built:0,slope:.5,gref:.25}},
 {id:'c_roads',w:{roads:1,haz:0,tree:.2,river:.5,built:.2,slope:1,gref:.10}},
 {id:'c_cost',w:{roads:1,haz:.5,tree:.1,river:.5,built:.2,slope:2,gref:.08}},
 {id:'c_safe',w:{roads:0,haz:10,tree:.2,river:.8,built:.5,slope:1,gref:.10}},
 {id:'c_safe2',w:{roads:0,haz:30,tree:.2,river:.8,built:.5,slope:1,gref:.10}},
 {id:'c_bal',w:{roads:1,haz:5,tree:.4,river:.8,built:.5,slope:1,gref:.10}},
 {id:'c_flood',w:{roads:1,haz:2,tree:.2,river:.8,built:.5,slope:1,gref:.10,flood:12}},
 {id:'c_env',w:{roads:1,haz:2,tree:2.5,river:.8,built:.5,slope:1,gref:.10,prot:8}},
 {id:'c_access',w:{roads:1,haz:2,tree:.2,river:.5,built:.1,slope:1,gref:.10,pop:2}},
 {id:'c_mix1',w:{roads:1,haz:5,tree:1,river:.8,built:.5,slope:1,gref:.10,flood:6,prot:4}},
 {id:'c_mix2',w:{roads:1,haz:3,tree:.3,river:.5,built:.2,slope:1.5,gref:.09,pop:1.5}},
 {id:'c_mix3',w:{roads:0,haz:5,tree:1,river:.8,built:.5,slope:1.3,gref:.09,flood:5}},
 {id:'c_cheap',w:{roads:.5,haz:0,tree:.1,river:.4,built:.1,slope:2.5,gref:.07}},
 {id:'c_safe3',w:{roads:1,haz:15,tree:.3,river:.8,built:.5,slope:1,gref:.10}},
 {id:'c_flood2',w:{roads:0,haz:3,tree:.3,river:.8,built:.5,slope:1,gref:.10,flood:25}},
 {id:'c_env2',w:{roads:0,haz:2,tree:5,river:.8,built:.5,slope:1,gref:.10,prot:20}},
 {id:'c_access2',w:{roads:.6,haz:2,tree:.2,river:.5,built:0,slope:1,gref:.10,pop:5}},
 {id:'c_mix4',w:{roads:1,haz:8,tree:2,river:.8,built:.5,slope:1.2,gref:.09,flood:10,prot:8,pop:1}}];
var OBJ=[['cost','Cost'],['risk','Landslide risk'],['flood','Flood exposure'],['clos','Closure resilience'],['env','Environment'],['ppl','People served']];
var STK=[['Planner',[.1667,.1667,.1667,.1667,.1667,.1667]],['PWD engineer',[.2524,.2196,.1987,.1098,.1098,.1098]],['Disaster management',[.0989,.2274,.1978,.1978,.0989,.1791]],['Environment department',[.1091,.1951,.1951,.1091,.2824,.1091]],['Local community',[.0984,.1759,.1759,.1968,.0984,.2546]]];
var SCEN=[{n:'Typical monsoon day (baseline)',d:0,f:1},{n:'Heavy day (90th percentile)',d:1.801,f:1.3},{n:'Heavy day (95th percentile)',d:2.237,f:1.5},{n:'Extreme day (99th percentile)',d:3.078,f:2.0}];
var HZ=null;
function setScen(k){S.scn=k;var n=G.w*G.h,i,d=SCEN[k].d;if(!HZ||HZ.length!==n)HZ=new Float32Array(n);for(i=0;i<n;i++){var h=Math.min(.995,Math.max(.005,G.haz[i]/255));HZ[i]=1/(1+Math.exp(-(Math.log(h/(1-h))+d)))}MULT={}}

var S={ready:false,loading:null,view:'2d',mode:'hill',lay:{road:1,riv:1,plc:1},show:{short:0,learn:1,bal:1,all:0},A:null,B:null,routes:null,busy:false,tx:0,ty:0,sc:1,ex:1.8,scn:0,wts:STK[0][1].slice(),stk:0,all:null,gl:null,rc:'route',full:false,drv:null,flown:'',towns:[],hashDone:false};
var G={};   // grid layers
function dark(){var t=document.documentElement.getAttribute('data-theme');if(t)return t==='dark';return window.matchMedia&&window.matchMedia('(prefers-color-scheme: dark)').matches}
function css(v){return getComputedStyle(document.documentElement).getPropertyValue(v).trim()}
async function inflate(b64,Type){var bin=atob(b64),u=new Uint8Array(bin.length),i;for(i=0;i<bin.length;i++)u[i]=bin.charCodeAt(i);var buf=await new Response(new Blob([u]).stream().pipeThrough(new DecompressionStream('deflate'))).arrayBuffer();return new Type(buf)}
function esc(s){return String(s).replace(/[&<>"]/g,function(c){return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]})}

/* ---------- geometry helpers ---------- */
function ll2rc(lon,lat){return [Math.floor((G.lat1-lat)/G.dlat),Math.floor((lon-G.lon0)/G.dlon)]}
function rc2ll(r,c){return [G.lon0+(c+.5)*G.dlon,G.lat1-(r+.5)*G.dlat]}
function okCell(i){return G.valid[i]&&G.inhp[i]}
function nearestOk(r,c){if(r<0||c<0||r>=G.h||c>=G.w)return null;for(var k=0;k<=6;k++)for(var dr=-k;dr<=k;dr++)for(var dc=-k;dc<=k;dc++){var rr=r+dr,cc=c+dc;if(rr<0||cc<0||rr>=G.h||cc>=G.w)continue;if(Math.max(Math.abs(dr),Math.abs(dc))!==k)continue;if(okCell(rr*G.w+cc))return [rr,cc]}return null}

/* ---------- build the page ---------- */
function build(){
  var root=$('hpRoot');
  root.innerHTML='<style>#hpCam,#hpFs{display:flex}#hpCam[hidden],#hpFs[hidden],#hpCred[hidden],#hp3Act[hidden],#hpRcWrap[hidden],#hpLsP[hidden]{display:none}</style><h2>Himachal Pradesh: the integrated planning twin, in 2D and 3D</h2>'+
  '<p class="lede">Choose any two places in the state, by name or by clicking. Eighteen route generators plan alignments between them, six objectives score each one (cost at PMGSY rates, landslide risk, flood exposure, closure resilience, environment, people served), and your stakeholder or weights pick one from the non-dominated set. The grid is about 340 m, so this is a corridor-level screening tool: it compares where a road could run, not exactly how it would be cut. Works across Kangra, Mandi, Kullu, Shimla, Kinnaur, Lahaul and Spiti.</p>'+
  '<div class="twkpi" id="hpKpi" aria-live="polite"></div>'+
  '<div class="bench"><div class="ctl">'+
   '<div><label for="hpA">From</label><select id="hpA"></select></div><div><label for="hpB">To</label><select id="hpB"></select></div>'+
   '<div class="chips"><button type="button" class="chip" id="hpSwap" aria-pressed="true">Swap</button><button type="button" class="chip" id="hpClear" aria-pressed="true">Clear</button><button type="button" class="chip" id="hpFit" aria-pressed="true">Fit view</button></div>'+
   '<div class="small" id="hpHint" style="color:var(--mute);font-size:12.5px"></div>'+
   '<div><label for="hpSc">Rainfall scenario</label><select id="hpSc"></select></div>'+
   '<div><label>Stakeholder</label><div class="chips" id="hpSt"></div></div>'+
   '<div><label>Or set your own weights</label><div id="hpWs"></div></div>'+
   '<div><label>View</label><div class="seg" id="hpView"><button type="button" data-v="2d" aria-pressed="true">2D map</button><button type="button" data-v="3d" aria-pressed="false">3D terrain</button></div></div>'+
   '<div><label>Terrain colour</label><div class="seg" id="hpMode" style="flex-wrap:wrap"><button type="button" data-m="hill" aria-pressed="true">Hillshade</button><button type="button" data-m="elev" aria-pressed="false">Elevation</button><button type="button" data-m="haz" aria-pressed="false">Landslide hazard</button><button type="button" data-m="slope" aria-pressed="false">Slope</button><button type="button" data-m="sat" aria-pressed="false">Satellite</button></div></div>'+
   '<div id="hpRcWrap" hidden><label>Route colour</label><div class="seg" id="hpRc"><button type="button" data-r="route" aria-pressed="true">By route</button><button type="button" data-r="grade" aria-pressed="false">By grade</button></div><div class="small" style="color:var(--mute);font-size:12px;margin-top:4px">Grade colours: green up to 6%, amber 6 to 13%, red above 13%, measured over about 2 km on the 340 m grid.</div></div>'+
   '<div><label>Layers</label><div class="chips" id="hpLay"></div></div><div><label>Routes shown</label><div class="chips" id="hpRoutes"></div></div>'+
   '<div id="hpExWrap" hidden><label for="hpEx">Vertical exaggeration <span id="hpExV" style="font-family:var(--mono)">1.8x</span></label><input id="hpEx" type="range" min="1" max="4" step="0.2" value="1.8" style="width:100%"></div>'+
   '<div class="chips" id="hp3Act" hidden><button type="button" class="chip" id="hpFly" aria-pressed="true">Fly to route</button><button type="button" class="chip" id="hpFull" aria-pressed="true">Full screen</button><button type="button" class="chip" id="hpTop" aria-pressed="true">Top view</button><button type="button" class="chip" id="hpDrive" aria-pressed="true">Drive the route (full screen)</button><button type="button" class="chip" id="hpKml" aria-pressed="true">Open in Google Earth (KML)</button></div>'+
  '</div><div style="min-width:0"><div class="mapbox" id="hpBox" style="touch-action:none"><canvas id="hpCv" style="display:block;width:100%;height:100%" role="img" aria-label="Map of Himachal Pradesh with routes between the chosen places"></canvas><div id="hpGl" hidden style="position:absolute;inset:0"></div><div class="mapnote" id="hpNote"></div>'+
   '<div id="hpCam" hidden style="position:absolute;right:10px;top:40px;flex-direction:column;gap:6px;z-index:3"><button type="button" class="chip" data-c="fit" aria-pressed="true">Fit</button><button type="button" class="chip" data-c="top" aria-pressed="true">Top</button><button type="button" class="chip" data-c="tilt" aria-pressed="true">Tilt</button><button type="button" class="chip" data-c="in" aria-pressed="true" aria-label="Zoom in">+</button><button type="button" class="chip" data-c="out" aria-pressed="true" aria-label="Zoom out">&minus;</button></div>'+
   '<div id="hpFs" hidden style="position:absolute;left:10px;top:10px;gap:8px;z-index:3"><button type="button" class="chip" id="hpFsExit" aria-pressed="true">Exit full screen</button><button type="button" class="chip" id="hpFsDrive" aria-pressed="true">Drive the route</button></div>'+
   '<div id="hpCred" hidden style="position:absolute;left:10px;bottom:8px;font-size:11px;color:var(--fg);background:color-mix(in srgb,var(--panel) 85%,transparent);padding:2px 8px;border-radius:4px;z-index:3"></div></div>'+
  '<div class="legend" id="hpLeg"></div></div></div>'+
  '<div class="panel" id="hpLsP" style="margin-top:16px" hidden><h3>Long section</h3><canvas id="hpLs" style="display:block;width:100%;height:230px" role="img" aria-label="Ground height along each route"></canvas><p style="color:var(--mute);font-size:12.5px;margin:8px 0 0">Ground height along each shown route. With By grade on, red marks stretches steeper than 13% over about 2 km, the 90th percentile of real roads in the Dharamshala tile. On a 340 m grid this understates short steep pitches.</p></div>'+
  '<div class="panel" style="margin-top:16px"><h3 id="hpTitle">Routes between your two places</h3><div class="scroll"><table id="hpTbl"></table></div><p id="hpTblNote" style="color:var(--mute);font-size:12.5px;margin:10px 0 0">Lengths are measured on the 340 m grid, so real alignments with hairpins are longer. Cost is building the alignment new at HP PWD PMGSY SOR 2021 rates (pavement, earthwork by cross-slope, retaining walls on steep ground, culverts) plus 30 years of expected landslide repair at the 2025 damage-memorandum norms; the repair event rate is assumed. Landslide risk is hazard-weighted km, flood exposure is km weighted by a height-above-drainage index, closure is expected closed days times thousands of people served, environment counts forest km plus 4 times protected-area km, and people served are residents within 1 km (WorldPop). Hazard is the Random Forest trained on the Dharamshala tile and applied statewide with no local landslide records. About 5% of the state at the western and northern edges is not covered.</p></div>';
  $('hpBox').style.aspectRatio=G.w+' / '+G.h;$('hpBox').style.maxHeight='78vh';
  var opts=S.towns.map(function(t,i){return '<option value="'+i+'">'+esc(t[0])+'</option>'}).join('');$('hpA').innerHTML='<option value="-1">Click on the map…</option>'+opts;$('hpB').innerHTML='<option value="-1">Click on the map…</option>'+opts;
  $('hpLay').innerHTML=[['road','Existing roads'],['riv','Rivers'],['plc','Places']].map(function(l){return '<button type="button" class="chip" data-l="'+l[0]+'" aria-pressed="'+!!S.lay[l[0]]+'">'+l[1]+'</button>'}).join('');
  $('hpRoutes').innerHTML=METHODS.concat([{id:'all',name:'All non-dominated routes',col:'#8a98a3'}]).map(function(m){return '<button type="button" class="chip" data-m="'+m.id+'" aria-pressed="'+!!S.show[m.id]+'"><span class="sw" style="background:'+m.col+';width:10px;height:10px;border-radius:3px;display:inline-block"></span>'+m.name+'</button>'}).join('');
  $('hpLeg').innerHTML='<span><span class="sw" style="background:#c9573e;opacity:.8"></span>relative landslide hazard</span><span><span class="sw" style="background:#4a86c8"></span>rivers</span><span><span class="sw" style="background:var(--fg);opacity:.6"></span>existing roads (OpenStreetMap)</span>';
  $('hpSc').innerHTML=SCEN.map(function(x,i){return '<option value="'+i+'">'+x.n+'</option>'}).join('');
  $('hpSt').innerHTML=STK.map(function(x,i){return '<button type="button" class="chip" data-s="'+i+'" aria-pressed="'+(i===S.stk)+'">'+x[0]+'</button>'}).join('');
  $('hpWs').innerHTML=OBJ.map(function(o,i){return '<div style="display:grid;grid-template-columns:120px 1fr 24px;gap:8px;align-items:center;font-size:12.5px;margin-bottom:4px"><span>'+o[1]+'</span><input type="range" min="0" max="5" step="1" data-i="'+i+'" value="'+Math.round(S.wts[i]/.2524*5)+'" aria-label="Weight for '+o[1]+'"><span class="wv">'+Math.round(S.wts[i]/.2524*5)+'</span></div>'}).join('');
  hint();
  $('hpA').addEventListener('change',function(){setTown('A',+this.value)});$('hpB').addEventListener('change',function(){setTown('B',+this.value)});
  $('hpSwap').addEventListener('click',function(){var t=S.A;S.A=S.B;S.B=t;sync();plan()});
  $('hpClear').addEventListener('click',function(){S.A=S.B=null;S.routes=null;sync();hint();tbl();draw()});
  $('hpFit').addEventListener('click',function(){fit(true);draw()});
  $('hpView').addEventListener('click',function(e){var b=e.target.closest('button');if(!b)return;setView(b.dataset.v)});
  $('hpMode').addEventListener('click',function(e){var b=e.target.closest('button');if(!b)return;S.mode=b.dataset.m;[].forEach.call($('hpMode').children,function(x){x.setAttribute('aria-pressed',x===b)});S.base=null;if(S.mode==='sat'&&S.view!=='3d'){setView('3d')}if(S.gl){S.gl.dirtyColors=true;gl3ApplyMode()}draw()});
  $('hpRc').addEventListener('click',function(e){var b=e.target.closest('button');if(!b)return;S.rc=b.dataset.r;[].forEach.call($('hpRc').children,function(x){x.setAttribute('aria-pressed',x===b)});if(S.gl)gl3Routes();lsDraw()});
  $('hpFly').addEventListener('click',gl3Fly);$('hpTop').addEventListener('click',function(){if(S.gl){S.gl.el=1.5;S.gl.dirty=true;gl3Render()}});$('hpFull').addEventListener('click',function(){setFull(true)});$('hpFsExit').addEventListener('click',function(){setFull(false)});
  $('hpDrive').addEventListener('click',driveToggle);$('hpFsDrive').addEventListener('click',driveToggle);$('hpKml').addEventListener('click',kml);
  $('hpCam').addEventListener('click',function(e){var b=e.target.closest('button');if(!b||!S.gl)return;var G3=S.gl,c=b.dataset.c;if(c==='fit')gl3Fit();else if(c==='top')G3.el=1.5;else if(c==='tilt')G3.el=.8;else if(c==='in')G3.dist=Math.max(25,G3.dist*.75);else G3.dist=Math.min(1200,G3.dist*1.33);G3.dirty=true;gl3Render()});
  document.addEventListener('keydown',function(e){if(!S.full)return;if(e.key==='Escape')setFull(false);if(e.key===' '){e.preventDefault();driveToggle()}});
  $('hpSc').addEventListener('change',function(){setScen(+this.value);if(S.A&&S.B)plan()});
  $('hpSt').addEventListener('click',function(e){var b=e.target.closest('button');if(!b)return;S.stk=+b.dataset.s;S.wts=STK[S.stk][1].slice();[].forEach.call($('hpSt').children,function(x){x.setAttribute('aria-pressed',x===b)});[].forEach.call($('hpWs').querySelectorAll('input'),function(inp,i){var v=Math.round(S.wts[i]/.2524*5);inp.value=v;inp.nextElementSibling.textContent=v});repick()});
  $('hpWs').addEventListener('input',function(e){var inp=e.target;if(inp.tagName!=='INPUT')return;inp.nextElementSibling.textContent=inp.value;var v=[].map.call($('hpWs').querySelectorAll('input'),function(x){return +x.value}),sum=v.reduce(function(a,b){return a+b},0);if(!sum)return;S.wts=v.map(function(x){return x/sum});S.stk=-1;[].forEach.call($('hpSt').children,function(x){x.setAttribute('aria-pressed',false)});repick()});
  $('hpLay').addEventListener('click',function(e){var b=e.target.closest('button');if(!b)return;var k=b.dataset.l;S.lay[k]=S.lay[k]?0:1;b.setAttribute('aria-pressed',!!S.lay[k]);S.base=null;draw()});
  $('hpRoutes').addEventListener('click',function(e){var b=e.target.closest('button');if(!b)return;var k=b.dataset.m;S.show[k]=S.show[k]?0:1;b.setAttribute('aria-pressed',!!S.show[k]);draw();if(S.gl)gl3Routes();lsDraw()});
  $('hpEx').addEventListener('input',function(){S.ex=+this.value;$('hpExV').textContent=S.ex+'x';if(S.gl){gl3Heights()}});
  var cv=$('hpCv');cv.addEventListener('pointerdown',pdown);cv.addEventListener('pointermove',pmove);cv.addEventListener('pointerup',pup);cv.addEventListener('pointercancel',pup);cv.addEventListener('wheel',wheel,{passive:false});
  if(window.ResizeObserver)new ResizeObserver(function(){resize()}).observe($('hpBox'));
  window.addEventListener('resize',resize);
}
function hint(){$('hpHint').textContent=!S.A?'Choose a start place, or click the map.':!S.B?'Now choose the destination, or click the map.':'Click the map again to start a new pair.'}
function sync(){$('hpA').value=S.A&&S.A.ti!=null?S.A.ti:-1;$('hpB').value=S.B&&S.B.ti!=null?S.B.ti:-1}
function setTown(w,i){if(i<0){S[w]=null}else{var t=S.towns[i],rc=ll2rc(t[1],t[2]),n=nearestOk(rc[0],rc[1]);S[w]=n?{r:n[0],c:n[1],ti:i,name:t[0]}:null}S.routes=null;hint();if(S.A&&S.B)plan();else{tbl();draw()}}

/* ---------- base image ---------- */
function shadeArr(){if(G.shade)return;var w=G.w,h=G.h,e=G.elev,s=new Float32Array(w*h),dxm=G.dlon*111320*Math.cos(31.7*Math.PI/180),dym=G.dlat*110574,r,c;
  for(r=1;r<h-1;r++)for(c=1;c<w-1;c++){var i=r*w+c;if(!e[i]){s[i]=.8;continue}var zx=((e[i+1]||e[i])-(e[i-1]||e[i]))/(2*dxm),zy=((e[i+w]||e[i])-(e[i-w]||e[i]))/(2*dym);var nx=-zx*2.2,ny=zy*2.2,nz=1,l=Math.sqrt(nx*nx+ny*ny+1);var d=(nx*-.6+ny*.6+nz*.55)/l;s[i]=Math.max(.15,Math.min(1,.55+.75*d))}
  G.shade=s}
function ramp(t){var st=[[0,[96,138,84]],[.25,[176,170,106]],[.5,[170,128,88]],[.75,[190,180,172]],[1,[246,246,246]]],i;t=Math.max(0,Math.min(1,t));for(i=1;i<st.length;i++)if(t<=st[i][0]){var a=st[i-1],b=st[i],u=(t-a[0])/(b[0]-a[0]);return [a[1][0]+(b[1][0]-a[1][0])*u,a[1][1]+(b[1][1]-a[1][1])*u,a[1][2]+(b[1][2]-a[1][2])*u]}return st[4][1]}
function cellColor(i,mode,dk){var sh=G.shade[i],hz=G.haz[i]/255,base,e=G.elev[i];
  if(mode==='elev'){base=ramp((e-300)/5200)}else if(mode==='haz'){var t=Math.max(0,Math.min(1,(hz-.08)/.6));base=dk?[40+t*190,48+t*(60-48)-t*10,52-t*20]:[232-t*22,232-t*170,228-t*190]}else if(mode==='slope'){var t2=Math.max(0,Math.min(1,G.slopemax[i]/3/40));base=[100+t2*130,160-t2*110,90-t2*50]}else{base=dk?[128,142,146]:[226,230,228]}
  var k=mode==='hill'?sh:(.45+.55*sh);return [base[0]*k,base[1]*k,base[2]*k]}
function paintBase(){shadeArr();var w=G.w,h=G.h,cv=document.createElement('canvas');cv.width=w;cv.height=h;var x=cv.getContext('2d'),img=x.createImageData(w,h),d=img.data,dk=dark(),i,n=w*h,bg=dk?[15,22,27]:[238,242,243],rd=dk?[236,240,242]:[40,48,54],rd2=dk?[170,182,190]:[90,100,108];
  for(i=0;i<n;i++){var o=i*4;if(!G.valid[i]){d[o+3]=0;continue}var c=cellColor(i,S.mode==='sat'?'hill':S.mode,dk);if(!G.inhp[i]){c=[c[0]*.45+bg[0]*.55,c[1]*.45+bg[1]*.55,c[2]*.45+bg[2]*.55]}
    if(S.lay.riv&&G.river[i]>45){c=[74,134,200]}
    if(S.lay.road&&G.road[i]>=2){c=G.road[i]===3?rd:rd2}
    d[o]=c[0];d[o+1]=c[1];d[o+2]=c[2];d[o+3]=255}
  x.putImageData(img,0,0);S.base=cv}

/* ---------- 2D drawing ---------- */
function resize(){var b=$('hpBox'),cv=$('hpCv');if(!b||!cv)return;var dpr=Math.min(window.devicePixelRatio||1,2),w=b.clientWidth,h=b.clientHeight;if(!w||!h)return;cv.width=Math.round(w*dpr);cv.height=Math.round(h*dpr);S.dpr=dpr;if(!S.fitted){fit(true)}if(S.view==='3d'&&S.gl)gl3Resize();draw();lsDraw()}
function vbox(){if(G.vb)return G.vb;var r0=G.h,r1=0,c0=G.w,c1=0,r,c;for(r=0;r<G.h;r+=3)for(c=0;c<G.w;c+=3){if(G.valid[r*G.w+c]){if(r<r0)r0=r;if(r>r1)r1=r;if(c<c0)c0=c;if(c>c1)c1=c}}G.vb=[Math.max(0,r0-6),Math.min(G.h-1,r1+6),Math.max(0,c0-6),Math.min(G.w-1,c1+6)];return G.vb}
function fit(force){var cv=$('hpCv');if(!cv.width)return;var b=vbox(),bw=b[3]-b[2]+1,bh=b[1]-b[0]+1,s=Math.min(cv.width/bw,cv.height/bh)*.97;S.sc=s;S.tx=(cv.width-bw*s)/2-b[2]*s;S.ty=(cv.height-bh*s)/2-b[0]*s;S.fitted=true}
function toCv(r,c){return [S.tx+(c+.5)*S.sc,S.ty+(r+.5)*S.sc]}
function draw(){if(S.view==='3d'){if(S.gl)gl3Render();return}var cv=$('hpCv');if(!cv||!cv.width||!G.w)return;if(!S.base)paintBase();var ctx=cv.getContext('2d'),dk=dark();ctx.setTransform(1,0,0,1,0,0);ctx.fillStyle=css('--land0')||(dk?'#0f161b':'#eef1f3');ctx.fillRect(0,0,cv.width,cv.height);ctx.imageSmoothingEnabled=true;ctx.drawImage(S.base,S.tx,S.ty,G.w*S.sc,G.h*S.sc);
  var dpr=S.dpr||1;
  if(S.routes){if(S.show.all&&S.all)S.all.forEach(function(r){line(ctx,r,'#8a98a3',1.4*dpr,.5)});METHODS.forEach(function(m){if(m.id==='bal'||!S.show[m.id])return;line(ctx,S.routes[m.id],m.col,3*dpr,.95)});var bm=METHODS[2];if(S.show.bal)line(ctx,S.routes.bal,bm.col,4.5*dpr,1)}
  if(S.lay.plc)places(ctx,dk,dpr);
  pin(ctx,S.A,'A',dk,dpr);pin(ctx,S.B,'B',dk,dpr);
  var n=$('hpNote');n.textContent='Himachal Pradesh · '+Math.round(G.dlat*110.574*1000)+' m grid · north is up'}
function line(ctx,p,col,wd,al){if(!p||!p.path||p.path.length<2)return;ctx.save();ctx.lineJoin='round';ctx.lineCap='round';ctx.strokeStyle=dark()?'rgba(0,0,0,.55)':'rgba(255,255,255,.8)';ctx.lineWidth=wd+2*(S.dpr||1);ctx.beginPath();p.path.forEach(function(i,k){var q=toCv(Math.floor(i/G.w),i%G.w);k?ctx.lineTo(q[0],q[1]):ctx.moveTo(q[0],q[1])});ctx.stroke();ctx.strokeStyle=col;ctx.globalAlpha=al;ctx.lineWidth=wd;ctx.stroke();ctx.restore()}
function pin(ctx,P,t,dk,dpr){if(!P)return;var q=toCv(P.r,P.c),r=9*dpr;ctx.save();ctx.beginPath();ctx.arc(q[0],q[1],r,0,6.283);ctx.fillStyle=t==='A'?'#ffffff':'#101a20';ctx.fill();ctx.lineWidth=2.5*dpr;ctx.strokeStyle=t==='A'?'#101a20':'#ffffff';ctx.stroke();ctx.fillStyle=t==='A'?'#101a20':'#ffffff';ctx.font='700 '+(10.5*dpr)+'px Inter,system-ui,sans-serif';ctx.textAlign='center';ctx.textBaseline='middle';ctx.fillText(t,q[0],q[1]+.5*dpr);ctx.restore()}
function places(ctx,dk,dpr){ctx.save();ctx.font='600 '+(11*dpr)+'px Inter,system-ui,sans-serif';ctx.textBaseline='middle';var used=[],fg=dk?'#eef3f5':'#16222a',halo=dk?'rgba(8,14,18,.85)':'rgba(255,255,255,.9)';S.towns.forEach(function(t,ti){var rc=ll2rc(t[1],t[2]),q=toCv(rc[0],rc[1]);var w=ctx.measureText(t[0]).width+10*dpr,bx=[q[0]+5*dpr,q[1]-7*dpr,q[0]+5*dpr+w,q[1]+7*dpr];for(var k=0;k<used.length;k++){var u=used[k];if(bx[0]<u[2]&&bx[2]>u[0]&&bx[1]<u[3]&&bx[3]>u[1])return}used.push(bx);ctx.beginPath();ctx.arc(q[0],q[1],2.6*dpr,0,6.283);ctx.fillStyle=fg;ctx.fill();ctx.lineWidth=3*dpr;ctx.strokeStyle=halo;ctx.strokeText(t[0],q[0]+6*dpr,q[1]);ctx.fillStyle=fg;ctx.fillText(t[0],q[0]+6*dpr,q[1])});ctx.restore()}

/* ---------- pointer handling (2D) ---------- */
var P={d:null};
function pdown(e){if(S.view!=='2d')return;e.target.setPointerCapture&&e.target.setPointerCapture(e.pointerId);P.d={x:e.clientX,y:e.clientY,tx:S.tx,ty:S.ty,moved:false}}
function pmove(e){if(!P.d)return;var dx=e.clientX-P.d.x,dy=e.clientY-P.d.y;if(Math.abs(dx)+Math.abs(dy)>4)P.d.moved=true;if(P.d.moved){var dpr=S.dpr||1;S.tx=P.d.tx+dx*dpr;S.ty=P.d.ty+dy*dpr;draw()}}
function pup(e){if(!P.d)return;var was=P.d;P.d=null;if(was.moved)return;var cv=$('hpCv'),b=cv.getBoundingClientRect(),dpr=S.dpr||1,px=(e.clientX-b.left)*dpr,py=(e.clientY-b.top)*dpr,c=Math.floor((px-S.tx)/S.sc),r=Math.floor((py-S.ty)/S.sc);clickCell(r,c)}
function wheel(e){if(S.view!=='2d')return;e.preventDefault();var cv=$('hpCv'),b=cv.getBoundingClientRect(),dpr=S.dpr||1,px=(e.clientX-b.left)*dpr,py=(e.clientY-b.top)*dpr,k=Math.exp(-e.deltaY*.0015),ns=Math.max(.3,Math.min(S.sc*k,14));var gx=(px-S.tx)/S.sc,gy=(py-S.ty)/S.sc;S.sc=ns;S.tx=px-gx*ns;S.ty=py-gy*ns;draw()}
function clickCell(r,c){var n=nearestOk(r,c);if(!n||(Math.abs(n[0]-r)>5||Math.abs(n[1]-c)>5)){$('hpHint').textContent='That point is outside the covered part of Himachal Pradesh. Click inside the state.';return}
  var pt={r:n[0],c:n[1],ti:null,name:'Point'};if(S.A&&S.B){S.A=pt;S.B=null;S.routes=null;tbl()}else if(!S.A){S.A=pt}else{S.B=pt}sync();hint();if(S.A&&S.B)plan();else draw()}

/* ---------- router ---------- */
var Hh={k:null,v:null,n:0};
function heapInit(cap){Hh.k=new Float32Array(cap);Hh.v=new Int32Array(cap);Hh.n=0}
function hpush(k,v){var i=Hh.n++,p;while(i>0){p=(i-1)>>1;if(Hh.k[p]<=k)break;Hh.k[i]=Hh.k[p];Hh.v[i]=Hh.v[p];i=p}Hh.k[i]=k;Hh.v[i]=v}
function hpop(){var k0=Hh.k[0],v0=Hh.v[0],n=--Hh.n,k=Hh.k[n],v=Hh.v[n],i=0,c;while((c=2*i+1)<n){if(c+1<n&&Hh.k[c+1]<Hh.k[c])c++;if(Hh.k[c]>=k)break;Hh.k[i]=Hh.k[c];Hh.v[i]=Hh.v[c];i=c}Hh.k[i]=k;Hh.v[i]=v;Hh.pk=k0;return v0}
var MULT={};
function mult(m){if(MULT[m.id])return MULT[m.id];var n=G.w*G.h,a=new Float32Array(n),w=m.w,i,mn=9;for(i=0;i<n;i++){if(!okCell(i)){a[i]=0;continue}var rd=G.road[i],hz=HZ[i],sl=G.slopemax[i]/3,f=1;if(w.roads&&rd){f=rd===3?.22:rd===2?.32:.5}else{f=(1+w.slope*Math.pow(sl/30,2))}
    f*=1+w.haz*hz*hz;f*=1+w.tree*G.tree[i]/100;if(!rd){if(G.river[i]>45)f*=1+w.river;if(G.built[i]>30)f*=1+w.built}if(w.flood)f*=1+w.flood*G.flood[i]/255;if(w.prot&&G.prot[i])f*=1+w.prot;if(w.pop)f/=1+w.pop*Math.min(1,G.pop[i]/1500);a[i]=f;if(f<mn)mn=f}
  MULT[m.id]={a:a,min:mn};return MULT[m.id]}
function astar(m,s,t){var w=G.w,h=G.h,n=w*h,M=mult(m),mu=M.a,wt=m.w,gref=wt.gref,E=G.elev,roads=wt.roads,dist=new Float32Array(n).fill(1e30),prev=new Int32Array(n).fill(-1),closed=new Uint8Array(n),tr=Math.floor(t/w),tc=t%w,kx=G.dlon*111320,ky=G.dlat*110574,cosr=new Float32Array(h),r;for(r=0;r<h;r++)cosr[r]=Math.cos((G.lat1-(r+.5)*G.dlat)*Math.PI/180);
  var hm=M.min*.98;function hh(i){var rr=Math.floor(i/w),cc=i%w,dx=(cc-tc)*kx*cosr[rr],dy=(rr-tr)*ky;return Math.sqrt(dx*dx+dy*dy)*hm}
  heapInit(Math.min(n*3,3000000));dist[s]=0;hpush(hh(s),s);var it=0;
  while(Hh.n>0){var u=hpop();if(closed[u])continue;closed[u]=1;if(u===t)break;if(++it>2500000||Hh.n>Hh.k.length-9)break;var ur=Math.floor(u/w),uc=u%w,du=dist[u];
    for(var dr=-1;dr<=1;dr++){var rr=ur+dr;if(rr<0||rr>=h)continue;for(var dc=-1;dc<=1;dc++){if(!dr&&!dc)continue;var cc=uc+dc;if(cc<0||cc>=w)continue;var v=rr*w+cc;if(closed[v]||!mu[v])continue;var dxm=dc*kx*cosr[rr],dym=dr*ky,d=Math.sqrt(dxm*dxm+dym*dym),dz=Math.abs((E[v]||E[u])-(E[u]||E[v])),g=dz/d,on=roads&&G.road[u]>0&&G.road[v]>0,pen=1+(g/gref)*(g/gref)*(on?.15:1),c=du+d*.5*(mu[u]+mu[v])*pen;if(c<dist[v]){dist[v]=c;prev[v]=u;hpush(c+hh(v),v)}}}}
  if(!closed[t])return null;var path=[],q=t;while(q>=0){path.push(q);q=prev[q]}path.reverse();return path}
function metrics(path){var w=G.w,kx=G.dlon*111320,ky=G.dlat*110574,len=0,hzSum=0,hzKm=0,road=0,climb=0,asc=0,lc=0,i,z=[],tree=0,mx=0;
  for(i=0;i<path.length;i++){var j=path[i];z.push(G.elev[j])}var zs=z.map(function(v,k){var a=0,c=0,q;for(q=Math.max(0,k-1);q<=Math.min(z.length-1,k+1);q++){a+=z[q];c++}return a/c});
  for(i=1;i<path.length;i++){var a=path[i-1],b=path[i],ar=Math.floor(a/w),br=Math.floor(b/w),ac=a%w,bc=b%w,cs=Math.cos((G.lat1-(br+.5)*G.dlat)*Math.PI/180),dx=(bc-ac)*kx*cs,dy=(br-ar)*ky,d=Math.sqrt(dx*dx+dy*dy)/1000,hz=(HZ[a]+HZ[b])/2,dz=zs[i]-zs[i-1],g=Math.abs(dz)/(d*1000),on=G.road[a]>0&&G.road[b]>0,sl=G.slopemax[b]/3;
    len+=d;hzSum+=hz*d;if(hz>=.5)hzKm+=d;if(on)road+=d;if(dz>0)asc+=dz;climb+=Math.abs(dz);tree+=G.tree[b]/100*d;if(G.elev[b]>mx)mx=G.elev[b];
    var build=d*(1+Math.pow(g/.08,2)+.5*sl/30)*(on?.35:1);lc+=build*1.4+d*6*hz*hz}
  return {len:len,hz:len?hzSum/len:0,hzKm:hzKm,roadPct:len?100*road/len:0,grade:len?100*climb/(len*1000):0,asc:asc,max:mx,cost:lc}}
var PAV=4.72e6,CUL=2.2e5,WF=7.5,EXC=235,WALL=19994,REP=211500,XING=4e5;
function objs(path){var m=metrics(path),w=G.w,kx=G.dlon*111320,ky=G.dlat*110574,n=path.length,i,con=0,rep=0,fl=0,env=0,clo=0,mark=new Uint8Array(0),ppl=0,fs=SCEN[S.scn].f;
  for(i=1;i<n;i++){var a=path[i-1],b=path[i],ar=Math.floor(a/w),br=Math.floor(b/w),cs=Math.cos((G.lat1-(br+.5)*G.dlat)*Math.PI/180),dx=((b%w)-(a%w))*kx*cs,dy=(br-ar)*ky,d=Math.sqrt(dx*dx+dy*dy)/1000,on=G.road[a]>0&&G.road[b]>0,sd=Math.min(G.slope[b]/3,50),tn=Math.min(1,Math.tan(sd*Math.PI/180)),ws=Math.max(0,Math.min(1,(sd-20)/20)),hz=(HZ[a]+HZ[b])/2;
    var per=PAV+CUL+.25*WF*WF*tn*1000*EXC+.2*ws*1000*WALL;con+=d*per;if(!on&&G.river[b]>=30)con+=XING;rep+=d*hz*hz*REP*30;fl+=d*G.flood[b]/255*fs;env+=d*(G.tree[b]/100+4*G.prot[b]);clo+=d*hz*hz*2}
  var seen={},r,c,k,R=3;for(i=0;i<n;i++){var pr=Math.floor(path[i]/w),pc=path[i]%w;for(r=-R;r<=R;r++)for(c=-R;c<=R;c++){if(r*r+c*c>R*R+1)continue;var rr=pr+r,cc=pc+c;if(rr<0||cc<0||rr>=G.h||cc>=w)continue;k=rr*w+cc;if(!seen[k]){seen[k]=1;ppl+=G.pop[k]}}}
  m.crore=(con+rep)/1e7;m.build=con/1e7;m.risk=m.len?m.hz*m.len:0;m.flood=fl;m.clos=clo*ppl/1000;m.env=env;m.ppl=ppl;m.f=[m.crore,m.risk,m.flood,m.clos,m.env,-ppl];return m}
function pkey(){return S.A&&S.B?[S.A.r,S.A.c,S.B.r,S.B.c].join():''}
function plan(){if(!S.A||!S.B)return;if(S.busy){S.again=true;return}S.busy=true;S.again=false;var key=pkey(),s=S.A.r*G.w+S.A.c,t=S.B.r*G.w+S.B.c,k=0,cand=[],seen={},routes={};S.routes=routes;S.all=null;$('hpKpi').innerHTML='';$('hpTbl').innerHTML='';draw();
  (function next(){if(pkey()!==key){S.busy=false;plan();return}if(k>=CANDS.length){S.busy=false;finish(cand);return}var c=CANDS[k++];$('hpTitle').textContent='Planning routes between '+(S.A.name||'A')+' and '+(S.B.name||'B')+': '+k+' of '+CANDS.length;
    setTimeout(function(){if(pkey()!==key){S.busy=false;plan();return}var p=astar(c,s,t);if(p){var h=p.length+':'+p[(p.length>>1)]+':'+p[(p.length>>2)];var e={path:p,m:objs(p),id:c.id};if(c.id==='c_short')routes.short=e;if(c.id==='c_roads')routes.learn=e;if(!seen[h]){seen[h]=1;cand.push(e)}}else if(c.id==='c_short')routes.short={path:null};
      if(c.id==='c_short'||c.id==='c_roads'){draw();if(S.gl)gl3Routes()}next()},16)})()}
function dominated(a,b){var i,le=true,lt=false;for(i=0;i<6;i++){if(b.m.f[i]>a.m.f[i]+1e-9)le=false;if(b.m.f[i]<a.m.f[i]-1e-9)lt=true}return le&&lt}
function nondom(c){return c.filter(function(a){return !c.some(function(b){return b!==a&&dominated(a,b)})})}
function pickBy(list){var w=S.wts,lo=[],hi=[],i;for(i=0;i<6;i++){var v=list.map(function(r){return r.m.f[i]});lo.push(Math.min.apply(0,v));hi.push(Math.max.apply(0,v))}var best=null,bs=1e9;list.forEach(function(r){var sc=0;for(i=0;i<6;i++){sc+=w[i]*(hi[i]>lo[i]?(r.m.f[i]-lo[i])/(hi[i]-lo[i]):0)}if(sc<bs){bs=sc;best=r}});return best}
function finish(cand){if(!S.routes)return;S.cand=cand;S.all=nondom(cand);S.routes.bal=pickBy(S.all);if(S.gl&&S.view==='3d'&&S.flown!==pkey()){S.flown=pkey();gl3Fly()}refresh()}
function repick(){if(!S.all||!S.all.length)return;S.routes.bal=pickBy(S.all);refresh()}
function refresh(){kpi();tbl();draw();if(S.gl)gl3Routes();lsDraw()}
function fmtO(i,v){return i===0?'₹ '+(v>=100?v.toFixed(0):v.toFixed(1))+' crore':i===5?Math.round(-v).toLocaleString():i===3?v.toFixed(0):v.toFixed(1)}
function kpi(){var b=S.routes&&S.routes.bal,r=S.routes&&S.routes.learn;if(!b||!b.m){$('hpKpi').innerHTML='';return}
  $('hpKpi').innerHTML=OBJ.map(function(o,i){var a=b.m.f[i],ref=r&&r.m?r.m.f[i]:null,hi=i===5,d=ref==null||ref===0?null:(a-ref)/Math.abs(ref)*100,good=d==null?null:d<0,sh=d==null?null:(hi?-d:d),lab=d==null?'':(Math.abs(d)<.5?'about the same as the road-following route':Math.abs(sh).toFixed(0)+'% '+(good?(hi?'more':'lower'):(hi?'fewer':'higher'))+' than the road-following route');
    return '<div class="tile"><span class="k">'+o[1]+'</span><b>'+fmtO(i,a)+'</b><span class="dl '+(d==null||Math.abs(d)<.5?'':(good?'up':'dn'))+'">'+(d==null||Math.abs(d)<.5?'':(good?'▲ ':'▼ '))+lab+'</span></div>'}).join('')}

/* ---------- results table ---------- */
function tbl(){var T=$('hpTbl');if(S.gl&&!S.routes)gl3Routes();if(!S.A||!S.B||!S.routes){$('hpTitle').textContent='Routes between your two places';T.innerHTML='';$('hpLsP').hidden=true;$('hpKpi').innerHTML='';return}
  var a=S.A.name||'A',b=S.B.name||'B',s=ll2d();$('hpTitle').textContent='Routes from '+a+' to '+b+(s?' · straight line '+s.toFixed(0)+' km':'')+(S.all?' · '+S.all.length+' non-dominated routes found':'');
  var h='<thead><tr><th>Route</th><th>Length (km)</th><th>Cost (₹ crore)</th><th>Landslide risk</th><th>Flood exposure</th><th>Closure</th><th>Environment</th><th>People served</th><th>On existing roads</th></tr></thead><tbody>';
  METHODS.slice().reverse().forEach(function(m){var r=S.routes[m.id],sw='<span class="sw" style="background:'+m.col+';width:10px;height:10px;border-radius:3px;display:inline-block"></span> ';
    if(!r){h+='<tr><td>'+sw+m.name+'</td><td colspan="8" style="color:var(--mute)">planning…</td></tr>';return}
    if(!r.path){h+='<tr><td>'+m.name+'</td><td colspan="8" style="color:var(--mute)">no route found</td></tr>';return}var x=r.m;h+='<tr><td>'+sw+'<b>'+m.name+'</b></td><td>'+x.len.toFixed(0)+'</td><td>'+x.crore.toFixed(x.crore>=100?0:1)+'</td><td>'+x.risk.toFixed(1)+'</td><td>'+x.flood.toFixed(1)+'</td><td>'+x.clos.toFixed(0)+'</td><td>'+x.env.toFixed(1)+'</td><td>'+Math.round(x.ppl).toLocaleString()+'</td><td>'+x.roadPct.toFixed(0)+'%</td></tr>'});
  T.innerHTML=h+'</tbody>';lsDraw()}
function ll2d(){if(!S.A||!S.B)return 0;var a=rc2ll(S.A.r,S.A.c),b=rc2ll(S.B.r,S.B.c),dx=(b[0]-a[0])*111.32*Math.cos((a[1]+b[1])/2*Math.PI/180),dy=(b[1]-a[1])*110.57;return Math.sqrt(dx*dx+dy*dy)}

/* ---------- 3D ---------- */
var KX,KY,SX,SZ,STR=2;
function setView(v){S.view=v;[].forEach.call($('hpView').children,function(x){x.setAttribute('aria-pressed',x.dataset.v===v)});$('hpExWrap').hidden=v!=='3d';$('hpRcWrap').hidden=v!=='3d';$('hp3Act').hidden=v!=='3d';$('hpCam').hidden=v!=='3d';if(v!=='3d'){if(S.full)setFull(false);$('hpCred').hidden=true}$('hpCv').style.visibility=v==='2d'?'visible':'hidden';$('hpGl').hidden=v!=='3d';if(v==='3d'){if(!window.THREE){lazyScript('three.min.js').then(function(){gl3Init();after3d();draw()}).catch(function(e){$('hpNote').textContent=e.message})}else{gl3Init();after3d();draw()}}else draw()}
function terrY(x,z){var c=Math.round((x+SX)/KX-.5),r=Math.round((z+SZ)/KY-.5);if(r<0||c<0||r>=G.h||c>=G.w)return null;return G.elev[r*G.w+c]/1000*S.ex}
function gl3Init(){if(S.gl){gl3Resize();gl3Render();return}var box=$('hpGl'),T=THREE,W=box.clientWidth||600,H=box.clientHeight||500;KX=G.dlon*111.32*Math.cos(31.7*Math.PI/180);KY=G.dlat*110.574;SX=G.w*KX/2;SZ=G.h*KY/2;
  var r=new T.WebGLRenderer({antialias:true,alpha:false});r.setPixelRatio(Math.min(window.devicePixelRatio||1,2));r.setSize(W,H);box.appendChild(r.domElement);r.domElement.style.cssText='display:block;width:100%;height:100%;touch-action:none';
  var sc=new T.Scene(),cam=new T.PerspectiveCamera(40,W/H,2,6000);var vb=vbox();S.gl={T:T,r:r,sc:sc,cam:cam,az:-.3,el:.8,dist:330,tg:new T.Vector3(((vb[2]+vb[3])/2+.5)*KX-SX,0,((vb[0]+vb[1])/2+.5)*KY-SZ),dirty:true,dirtyColors:true,routes:[]};
  var w2=Math.ceil(G.w/STR),h2=Math.ceil(G.h/STR),n=w2*h2,pos=new Float32Array(n*3),col=new Float32Array(n*3),idx=new Uint32Array((w2-1)*(h2-1)*6),k=0,i,j;S.gl.w2=w2;S.gl.h2=h2;
  for(j=0;j<h2;j++)for(i=0;i<w2;i++){var q=j*w2+i;pos[q*3]=(i*STR+.5)*KX-SX;pos[q*3+2]=(j*STR+.5)*KY-SZ}
  for(j=0;j<h2-1;j++)for(i=0;i<w2-1;i++){var a=j*w2+i,b=a+1,c=a+w2,d=c+1;idx[k++]=a;idx[k++]=c;idx[k++]=b;idx[k++]=b;idx[k++]=c;idx[k++]=d}
  var g=new T.BufferGeometry();g.setAttribute('position',new T.BufferAttribute(pos,3));g.setAttribute('color',new T.BufferAttribute(col,3));g.setIndex(new T.BufferAttribute(idx,1));var mesh=new T.Mesh(g,new T.MeshBasicMaterial({vertexColors:true}));sc.add(mesh);S.gl.mesh=mesh;S.gl.geo=g;S.gl.vcMat=mesh.material;
  gl3Heights();gl3Colors();gl3Routes();if(S.mode==='sat')gl3ApplyMode();var cv=r.domElement,st={d:null};
  cv.addEventListener('contextmenu',function(e){e.preventDefault()});
  cv.addEventListener('pointerdown',function(e){cv.setPointerCapture(e.pointerId);st.d={x:e.clientX,y:e.clientY,az:S.gl.az,el:S.gl.el,tg:S.gl.tg.clone(),pan:e.button===2||e.shiftKey,moved:false}});
  cv.addEventListener('pointermove',function(e){var d=st.d;if(!d)return;var dx=e.clientX-d.x,dy=e.clientY-d.y;if(Math.abs(dx)+Math.abs(dy)>4)d.moved=true;if(!d.moved)return;var G3=S.gl;if(d.pan){var sp=G3.dist*.0016,cx=Math.cos(G3.az),sx=Math.sin(G3.az);G3.tg.x=d.tg.x-dx*cx*sp-dy*sx*sp;G3.tg.z=d.tg.z+dx*sx*sp-dy*cx*sp}else{G3.az=d.az-dx*.006;G3.el=Math.max(.12,Math.min(1.5,d.el+dy*.005))}G3.dirty=true;gl3Render()});
  cv.addEventListener('pointerup',function(e){var d=st.d;st.d=null;if(d&&!d.moved&&!d.pan)gl3Click(e)});
  cv.addEventListener('wheel',function(e){e.preventDefault();var G3=S.gl;G3.dist=Math.max(25,Math.min(1200,G3.dist*Math.exp(e.deltaY*.0012)));G3.dirty=true;gl3Render()},{passive:false});
  gl3Resize();gl3Render()}
function gl3Heights(){var G3=S.gl;if(!G3)return;var p=G3.geo.attributes.position,w2=G3.w2,h2=G3.h2,i,j;for(j=0;j<h2;j++)for(i=0;i<w2;i++){var r=Math.min(G.h-1,j*STR),c=Math.min(G.w-1,i*STR),e=G.elev[r*G.w+c];p.array[(j*w2+i)*3+1]=e/1000*S.ex}p.needsUpdate=true;gl3Routes();G3.dirty=true;gl3Render()}
function gl3Colors(){var G3=S.gl;if(!G3)return;shadeArr();var c=G3.geo.attributes.color,w2=G3.w2,h2=G3.h2,i,j,dk=dark(),bg=dk?[15,22,27]:[238,242,243];for(j=0;j<h2;j++)for(i=0;i<w2;i++){var r=Math.min(G.h-1,j*STR),cc=Math.min(G.w-1,i*STR),q=r*G.w+cc,o=(j*w2+i)*3,col;if(!G.valid[q]){col=bg}else{col=cellColor(q,S.mode==='hill'||S.mode==='sat'?'elev':S.mode,dk);if(!G.inhp[q])col=[col[0]*.5+bg[0]*.5,col[1]*.5+bg[1]*.5,col[2]*.5+bg[2]*.5];if(S.lay.riv&&G.river[q]>45)col=[74,134,200];if(S.lay.road&&G.road[q]>=2)col=dk?[236,240,242]:[40,48,54]}c.array[o]=col[0]/255;c.array[o+1]=col[1]/255;c.array[o+2]=col[2]/255}c.needsUpdate=true;G3.dirtyColors=false}
function gl3Routes(){var G3=S.gl;if(!G3)return;var T=G3.T;G3.routes.forEach(function(m){G3.sc.remove(m);m.geometry.dispose()});G3.routes=[];if(!S.routes)return;
  var add=function(id,col,rad,rr){var r=rr||S.routes[id];if(!r||!r.path||(!rr&&!S.show[id]))return;var pts=[],p=r.path,step=Math.max(1,Math.floor(p.length/320)),k;for(k=0;k<p.length;k+=step){var i=p[k],rr=Math.floor(i/G.w),cc=i%G.w;pts.push(new T.Vector3((cc+.5)*KX-SX,G.elev[i]/1000*S.ex+.25,(rr+.5)*KY-SZ))}var li=p[p.length-1];pts.push(new T.Vector3((li%G.w+.5)*KX-SX,G.elev[li]/1000*S.ex+.25,(Math.floor(li/G.w)+.5)*KY-SZ));if(pts.length<2)return;var segs=Math.min(pts.length*2,600),cu=new T.CatmullRomCurve3(pts),tube=new T.TubeGeometry(cu,segs,rad,5,false),mat=new T.MeshBasicMaterial({color:col});
    if(S.rc==='grade'){var gr=r.gr||(r.gr=gradeArr(p)),ps=tube.attributes.position,cols=new Float32Array(ps.count*3),j,q;for(j=0;j<=segs;j++){var pi=Math.min(p.length-1,Math.round(j/segs*(p.length-1))),gg=gr.g[pi],cc2=gg<=6?[.2,.72,.42]:gg<=13?[.92,.66,.14]:[.82,.2,.14];for(q=0;q<6;q++){var o=(j*6+q)*3;if(o+2>=cols.length)break;cols[o]=cc2[0];cols[o+1]=cc2[1];cols[o+2]=cc2[2]}}tube.setAttribute('color',new T.BufferAttribute(cols,3));mat=new T.MeshBasicMaterial({vertexColors:true})}
    var mesh=new T.Mesh(tube,mat);G3.sc.add(mesh);G3.routes.push(mesh)};
  var th=(S.drv&&S.drv.on)?.03:1;if(S.show.all&&S.all)S.all.forEach(function(r){add('all','#8a98a3',.16*th,r)});METHODS.forEach(function(m){if(m.id!=='bal')add(m.id,m.col,.38*th)});add('bal',METHODS[2].col,.6*th);
  [['A',S.A,0xffffff],['B',S.B,0x101a20]].forEach(function(x){if(!x[1])return;var i=x[1].r*G.w+x[1].c,sp=new T.Mesh(new T.SphereGeometry(1.6,14,10),new T.MeshBasicMaterial({color:x[2]}));sp.position.set((x[1].c+.5)*KX-SX,G.elev[i]/1000*S.ex+1.6,(x[1].r+.5)*KY-SZ);G3.sc.add(sp);G3.routes.push(sp)});G3.dirty=true;gl3Render()}
function gl3Resize(){var G3=S.gl,box=$('hpGl');if(!G3||!box.clientWidth)return;G3.r.setSize(box.clientWidth,box.clientHeight);G3.cam.aspect=box.clientWidth/box.clientHeight;G3.cam.updateProjectionMatrix();G3.dirty=true;gl3Render()}
function gl3Render(){var G3=S.gl;if(!G3||S.view!=='3d'||(S.drv&&S.drv.on))return;if(G3.dirtyColors)gl3Colors();var c=G3.cam,d=G3.dist;c.position.set(G3.tg.x+d*Math.cos(G3.el)*Math.sin(G3.az),G3.tg.y+d*Math.sin(G3.el),G3.tg.z+d*Math.cos(G3.el)*Math.cos(G3.az));c.lookAt(G3.tg);G3.sc.background=new G3.T.Color(dark()?0x0f161b:0xeef1f3);G3.r.render(G3.sc,c);$('hpNote').textContent='3D · drag to rotate · scroll to zoom · right-drag or Shift-drag to pan · click to set A and B'}
function gl3Click(e){var G3=S.gl,T=G3.T,cv=G3.r.domElement,b=cv.getBoundingClientRect(),nx=((e.clientX-b.left)/b.width)*2-1,ny=-((e.clientY-b.top)/b.height)*2+1,v=new T.Vector3(nx,ny,.5).unproject(G3.cam),o=G3.cam.position,dir=v.sub(o).normalize(),t=0,step=1.2,py=null,hit=null;G3.cam.updateMatrixWorld();
  for(t=2;t<3500;t+=step){var x=o.x+dir.x*t,y=o.y+dir.y*t,z=o.z+dir.z*t,h=terrY(x,z);if(h!==null&&y<=h){hit=[x,z];break}}
  if(!hit)return;var c=Math.floor((hit[0]+SX)/KX),r=Math.floor((hit[1]+SZ)/KY);clickCell(r,c)}


/* ---------- 3D controls: grade colours, fly-to, satellite, drive, KML, long section ---------- */
function routeList(){var out=[];METHODS.forEach(function(m){var r=S.routes&&S.routes[m.id];if(r&&r.path&&S.show[m.id])out.push({m:m,r:r})});return out}
function gradeArr(path){var n=path.length,w=G.w,kx=G.dlon*111320,ky=G.dlat*110574,d=new Float32Array(n),i;
  for(i=1;i<n;i++){var a=path[i-1],b=path[i],br=Math.floor(b/w),ar=Math.floor(a/w),dx=((b%w)-(a%w))*kx*Math.cos((G.lat1-(br+.5)*G.dlat)*Math.PI/180),dy=(br-ar)*ky;d[i]=d[i-1]+Math.sqrt(dx*dx+dy*dy)}
  var g=new Float32Array(n),W=3;for(i=0;i<n;i++){var a2=Math.max(0,i-W),b2=Math.min(n-1,i+W),dd=d[b2]-d[a2];g[i]=dd>0?100*Math.abs(G.elev[path[b2]]-G.elev[path[a2]])/dd:0}
  return {d:d,g:g}}
function after3d(){if(S.routes&&!S.busy&&S.flown!==pkey()){S.flown=pkey();gl3Fly()}}
function gl3Fly(){var G3=S.gl;if(!G3)return;var L=routeList(),pts=[];L.forEach(function(x){x.r.path.forEach(function(i,k){if(k%4===0)pts.push(i)})});if(!pts.length&&S.A&&S.B)pts=[S.A.r*G.w+S.A.c,S.B.r*G.w+S.B.c];if(!pts.length)return;
  var r0=1e9,r1=-1,c0=1e9,c1=-1,ey=0;pts.forEach(function(i){var r=Math.floor(i/G.w),c=i%G.w;if(r<r0)r0=r;if(r>r1)r1=r;if(c<c0)c0=c;if(c>c1)c1=c;ey+=G.elev[i]});
  var span=Math.max((c1-c0)*KX,(r1-r0)*KY,25);G3.tg.set(((c0+c1)/2+.5)*KX-SX,ey/pts.length/1000*S.ex,((r0+r1)/2+.5)*KY-SZ);G3.dist=Math.max(25,Math.min(1200,span*1.4));G3.az=-.3;G3.el=.9;G3.dirty=true;gl3Render()}
function gl3Fit(){var G3=S.gl,vb=vbox();G3.tg.set(((vb[2]+vb[3])/2+.5)*KX-SX,0,((vb[0]+vb[1])/2+.5)*KY-SZ);G3.dist=330;G3.az=-.3;G3.el=.8}
function gl3Sat(done){var G3=S.gl;if(G3.sat&&G3.sat.mat){done(true);return}if(G3.sat&&G3.sat.busy)return;G3.sat={busy:true};var z=10,n=Math.pow(2,z),T=THREE;
  var tx=function(lon){return (lon+180)/360*n},ty=function(lat){var r=lat*Math.PI/180;return (1-Math.log(Math.tan(r)+1/Math.cos(r))/Math.PI)/2*n};
  var lonR=G.lon0+G.w*G.dlon,latB=G.lat1-G.h*G.dlat,x0=Math.floor(tx(G.lon0)),x1=Math.floor(tx(lonR)),y0=Math.floor(ty(G.lat1)),y1=Math.floor(ty(latB)),nxT=x1-x0+1,nyT=y1-y0+1;
  var cvs=document.createElement('canvas');cvs.width=nxT*256;cvs.height=nyT*256;var c=cvs.getContext('2d');c.fillStyle='#333';c.fillRect(0,0,cvs.width,cvs.height);var total=nxT*nyT,ok=0,bad=0;
  var fin=function(){if(ok+bad<total)return;if(ok<total*.6){G3.sat=null;done(false);return}
    var tex=new T.CanvasTexture(cvs);tex.anisotropy=8;tex.colorSpace=T.SRGBColorSpace||tex.colorSpace;var uv=new Float32Array(G3.w2*G3.h2*2),i,j,k=0;
    for(j=0;j<G3.h2;j++)for(i=0;i<G3.w2;i++){var gx=Math.min(i*STR,G.w-1)+.5,gy=Math.min(j*STR,G.h-1)+.5,lon=G.lon0+gx*G.dlon,lat=G.lat1-gy*G.dlat;uv[k++]=(tx(lon)-x0)/nxT;uv[k++]=1-(ty(lat)-y0)/nyT}
    G3.geo.setAttribute('uv',new T.BufferAttribute(uv,2));G3.sat={tex:tex,mat:new T.MeshBasicMaterial({map:tex})};done(true)};
  for(var yy=y0;yy<=y1;yy++)for(var xx=x0;xx<=x1;xx++)(function(xx,yy){var im=new Image();im.crossOrigin='anonymous';im.onload=function(){c.drawImage(im,(xx-x0)*256,(yy-y0)*256);ok++;fin()};im.onerror=function(){bad++;fin()};im.src='https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/'+z+'/'+yy+'/'+xx})(xx,yy)}
function gl3ApplyMode(){var G3=S.gl;if(!G3)return;var cr=$('hpCred');
  if(S.mode==='sat'){if(G3.sat&&G3.sat.mat){G3.mesh.material=G3.sat.mat;cr.hidden=false;cr.textContent='Imagery: Esri, Maxar, Earthstar Geographics, and the GIS user community. Shown for orientation only.';G3.dirty=true;gl3Render();return}
    cr.hidden=false;cr.textContent='Loading satellite imagery (needs internet)…';gl3Sat(function(ok){if(ok){G3.mesh.material=G3.sat.mat;cr.textContent='Imagery: Esri, Maxar, Earthstar Geographics, and the GIS user community. Shown for orientation only.'}else{cr.textContent='Satellite imagery could not be loaded (offline, or the tile server refused). Showing elevation colours instead.';S.mode='elev';[].forEach.call($('hpMode').children,function(x){x.setAttribute('aria-pressed',x.dataset.m==='elev')});G3.mesh.material=G3.vcMat;G3.dirtyColors=true}G3.dirty=true;gl3Render()});return}
  cr.hidden=true;G3.mesh.material=G3.vcMat;G3.dirtyColors=true;G3.dirty=true;gl3Render()}
function fsState(on){S.full=!!on;$('hpFs').hidden=!on;if(!on&&S.drv&&S.drv.on)driveStop();resize();if(S.gl){S.gl.dirty=true;gl3Render()}}
function setFull(on){var b=$('hpBox');if(!!on===!!S.full)return;
  if(on){var css=function(){b.dataset.st=b.style.cssText;b.style.cssText='position:fixed;inset:0;z-index:100;width:100vw;height:100vh;max-height:none;aspect-ratio:auto;border-radius:0;touch-action:none';document.body.style.overflow='hidden';S.cssFull=true;fsState(true)};
    if(b.requestFullscreen){S.cssFull=false;b.requestFullscreen().then(function(){fsState(true)}).catch(css)}else css()}
  else{if(S.cssFull){b.style.cssText=b.dataset.st||'';document.body.style.overflow='';S.cssFull=false;fsState(false)}else if(document.fullscreenElement){document.exitFullscreen()}else fsState(false)}}
document.addEventListener('fullscreenchange',function(){if(!document.fullscreenElement&&S.full&&!S.cssFull)fsState(false)});
function driveLabel(){var t=S.drv&&S.drv.on?'Pause':'Drive the route';$('hpFsDrive').textContent=t;$('hpDrive').textContent=S.drv&&S.drv.on?'Pause driving':'Drive the route (full screen)'}
function driveToggle(){var G3=S.gl;if(!G3)return;if(S.drv&&S.drv.on){driveStop();return}var pick=null;['bal','safe','learn','short'].forEach(function(id){if(!pick)routeList().forEach(function(x){if(x.m.id===id)pick=x})});if(!pick)return;if(!S.full)setFull(true);
  var T=G3.T,pts=pick.r.path.map(function(i){return new T.Vector3(((i%G.w)+.5)*KX-SX,G.elev[i]/1000*S.ex,(Math.floor(i/G.w)+.5)*KY-SZ)}),cum=[0],k;for(k=1;k<pts.length;k++)cum.push(cum[k-1]+pts[k].distanceTo(pts[k-1]));
  var keep=S.drv&&S.drv.key===pkey()+pick.m.id&&S.drv.d<cum[cum.length-1]-1?S.drv.d:0;S.drv={on:true,pts:pts,cum:cum,d:keep,t:performance.now(),key:pkey()+pick.m.id};G3.cam.near=.05;G3.cam.updateProjectionMatrix();gl3Routes();driveLabel();requestAnimationFrame(driveFrame)}
function driveStop(){if(S.drv)S.drv.on=false;driveLabel();if(S.gl){S.gl.cam.near=2;S.gl.cam.updateProjectionMatrix();gl3Routes();S.gl.dirty=true;gl3Render()}}
function driveFrame(){var D=S.drv,G3=S.gl;if(!D||!D.on||!G3)return;var now=performance.now(),dt=Math.min((now-D.t)/1000,.1);D.t=now;var tot=D.cum[D.cum.length-1];D.d=Math.min(tot,D.d+1.4*dt);
  var at=function(d){var lo=0,hi=D.cum.length-1;while(hi-lo>1){var m=(lo+hi)>>1;if(D.cum[m]<=d)lo=m;else hi=m}var u=(d-D.cum[lo])/Math.max(1e-6,D.cum[hi]-D.cum[lo]);return D.pts[lo].clone().lerp(D.pts[hi],u)};
  var p=at(Math.max(0,D.d-1.6)),q=at(Math.min(tot,D.d+2.5));p.y+=.6;q.y+=.1;G3.cam.position.copy(p);G3.cam.lookAt(q);G3.sc.background=new G3.T.Color(dark()?0x0f161b:0xeef1f3);G3.r.render(G3.sc,G3.cam);$('hpNote').textContent='Driving · '+D.d.toFixed(0)+' of '+tot.toFixed(0)+' km · Space to pause · Esc to exit';
  if(D.d>=tot){driveStop();return}requestAnimationFrame(driveFrame)}
function kml(){var L=routeList();if(!L.length)return;var hex=function(c){c=c.replace('#','');return 'ff'+c.substr(4,2)+c.substr(2,2)+c.substr(0,2)};
  var k='<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="http://www.opengis.net/kml/2.2"><Document><name>Road Twin Himachal routes, '+esc(S.A.name||'A')+' to '+esc(S.B.name||'B')+'</name>';
  L.forEach(function(x){var co=x.r.path.map(function(i){var ll=rc2ll(Math.floor(i/G.w),i%G.w);return ll[0].toFixed(5)+','+ll[1].toFixed(5)+','+G.elev[i]}).join(' ');k+='<Placemark><name>'+esc(x.m.name)+' ('+x.r.m.len.toFixed(0)+' km on a 340 m grid)</name><Style><LineStyle><color>'+hex(x.m.col)+'</color><width>4</width></LineStyle></Style><LineString><tessellate>1</tessellate><coordinates>'+co+'</coordinates></LineString></Placemark>'});
  k+='</Document></kml>';var a=document.createElement('a');a.href=URL.createObjectURL(new Blob([k],{type:'application/vnd.google-earth.kml+xml'}));a.download='road_twin_himachal.kml';document.body.appendChild(a);a.click();setTimeout(function(){URL.revokeObjectURL(a.href);a.remove()},500)}
function lsDraw(){var P=$('hpLsP'),cv=$('hpLs');if(!P||!cv)return;var L=routeList();if(!L.length){P.hidden=true;return}P.hidden=false;var dpr=Math.min(window.devicePixelRatio||1,2),W=cv.clientWidth,H=230;if(!W)return;cv.width=Math.round(W*dpr);cv.height=Math.round(H*dpr);var x=cv.getContext('2d');x.setTransform(dpr,0,0,dpr,0,0);x.clearRect(0,0,W,H);
  var fg=css('--fg')||'#222',mute=css('--mute')||'#888',line=css('--line')||'#ccc',pl=46,pr=12,pt=10,pb=24,mx=0,lo=1e9,hi=-1e9;L.forEach(function(o){var gr=o.r.gr||(o.r.gr=gradeArr(o.r.path));o.gr=gr;mx=Math.max(mx,gr.d[gr.d.length-1]/1000);o.r.path.forEach(function(i){var e=G.elev[i];if(e<lo)lo=e;if(e>hi)hi=e})});
  lo=Math.floor(lo/100)*100;hi=Math.ceil(hi/100)*100;if(hi<=lo)hi=lo+100;var X=function(d){return pl+(W-pl-pr-14)*d/Math.max(mx,1)},Y=function(e){return pt+(H-pt-pb)*(1-(e-lo)/(hi-lo))};
  x.font='11px system-ui,sans-serif';x.fillStyle=mute;x.strokeStyle=line;x.lineWidth=1;var t;for(t=0;t<=4;t++){var e=lo+(hi-lo)*t/4,yy=Y(e);x.beginPath();x.moveTo(pl,yy);x.lineTo(W-pr,yy);x.stroke();x.textAlign='right';x.fillText(Math.round(e)+' m',pl-6,yy+4)}
  x.textAlign='center';for(t=0;t<=5;t++){var d=mx*t/5;x.fillText(d.toFixed(0)+' km',X(d),H-6)}
  L.forEach(function(o){var p=o.r.path,gr=o.gr,i;x.lineWidth=o.m.id==='bal'?2.6:1.8;for(i=1;i<p.length;i++){var g=gr.g[i];x.strokeStyle=S.rc==='grade'?(g<=6?'#33b86b':g<=13?'#eaa824':'#d1331f'):o.m.col;x.beginPath();x.moveTo(X(gr.d[i-1]/1000),Y(G.elev[p[i-1]]));x.lineTo(X(gr.d[i]/1000),Y(G.elev[p[i]]));x.stroke()}})}

/* ---------- open ---------- */
async function load(){if(S.loading)return S.loading;S.loading=(async function(){$('hpRoot').innerHTML='<p class="lede">Loading the Himachal grid…</p>';var j=await (await fetch('data/hp.json')).json();G.w=j.w;G.h=j.h;G.lon0=j.lon0;G.lat1=j.lat1;G.dlon=j.dlon;G.dlat=j.dlat;
  G.elev=await inflate(j.elev,Uint16Array);var names=['slope','slopemax','haz','hazmax','tree','built','river','road','inhp','valid'],k;for(k=0;k<names.length;k++)G[names[k]]=await inflate(j[names[k]],Uint8Array);G.pop=await inflate(j.pop,Uint16Array);G.prot=await inflate(j.prot,Uint8Array);G.flood=await inflate(j.flood,Uint8Array);setScen(0);
  S.towns=TOWNS.filter(function(t){var rc=ll2rc(t[1],t[2]),n=nearestOk(rc[0],rc[1]);return n&&Math.abs(n[0]-rc[0])<=2&&Math.abs(n[1]-rc[1])<=2});S.ready=true;build();setTimeout(function(){resize()},30)})();return S.loading}
function fromHash(q){if(S.hashDone||!q)return;var a=/(?:^|&)a=([^&]+)/.exec(q),b=/(?:^|&)b=([^&]+)/.exec(q);if(!a||!b)return;var f=function(n){n=decodeURIComponent(n).toLowerCase();for(var i=0;i<S.towns.length;i++)if(S.towns[i][0].toLowerCase()===n)return i;return -1},ia=f(a[1]),ib=f(b[1]);if(ia<0||ib<0)return;S.hashDone=true;setTown('A',ia);setTown('B',ib);sync()}
window.hpState=S;window.hpOpen=function(q){if(typeof DecompressionStream==='undefined'){$('hpRoot').innerHTML='<p class="lede">This tab needs a current browser (Chrome, Edge, Safari 16.4+ or Firefox 113+).</p>';return}
  load().then(function(){if(!S.A&&!S.B&&!S.hashDone){var def=q&&/a=/.test(q);if(def)fromHash(q);else{S.hashDone=true;var ia=-1,ib=-1,i;for(i=0;i<S.towns.length;i++){if(S.towns[i][0]==='Kangra')ia=i;if(S.towns[i][0]==='Shimla')ib=i}if(ia>=0&&ib>=0){setTown('A',ia);setTown('B',ib);sync()}}}else if(q)fromHash(q);resize();draw()}).catch(function(e){$('hpRoot').innerHTML='<p class="lede">Could not load the Himachal grid: '+esc(e.message)+'</p>'})};
window.addEventListener('hashchange',function(){if(S.ready&&(location.hash||'').indexOf('#hp')===0){setTimeout(resize,30)}});
})();
