/* Live route planner core: runs the same cost models as the Python routers on the study-area grid inside the page.
   No DOM here, so it can be tested in Node. Exposes LiveCore.{init, plan, evaluate}. */
var LiveCore=(function(){
  var G,P,S={},N=0,Wd=0,Hd=0,cache={};
  var DY=[-1,-1,-1,0,0,1,1,1],DX=[-1,0,1,-1,1,-1,0,1];
  function sig(z){return 1/(1+Math.exp(-z))}
  function lg(p){p=Math.min(Math.max(p,1e-6),1-1e-6);return Math.log(p/(1-p))}
  async function inflate(b64){var bin=atob(b64),u=new Uint8Array(bin.length);for(var i=0;i<bin.length;i++)u[i]=bin.charCodeAt(i);
    var ds=new DecompressionStream('deflate');return new Uint8Array(await new Response(new Blob([u]).stream().pipeThrough(ds)).arrayBuffer())}
  async function init(live){
    G=live.grid;P=live.params;Wd=G.w;Hd=G.h;N=Wd*Hd;cache={};var sc=P.scales,Ls=live.layers,raw={};
    for(var k in Ls)raw[k]=await inflate(Ls[k]);
    var el=new Int16Array(raw.elev.buffer,raw.elev.byteOffset,N);
    S.z=new Float32Array(N);S.ts=new Float32Array(N);S.slope=new Float32Array(N);S.haz0=new Float32Array(N);S.ns=new Float32Array(N);S.rel=new Float32Array(N);S.ridge=new Float32Array(N);S.valley=new Float32Array(N);S.lc=raw.lc;S.constr=new Float32Array(N);S.stream=new Uint8Array(N);
    var lo=P.constr_lo_hi[0],hi=P.constr_lo_hi[1];
    for(var i=0;i<N;i++){S.z[i]=el[i]/sc.elev;var sd=raw.slope[i]/sc.slope;S.slope[i]=sd;S.ts[i]=Math.tan(sd*Math.PI/180);S.haz0[i]=raw.haz[i]/sc.haz;S.ns[i]=raw.nstream[i]/sc.nstream;S.rel[i]=raw.relief[i]/sc.relief;S.ridge[i]=raw.ridge[i]/sc.ridge;S.valley[i]=raw.valley[i]/sc.valley;
      S.constr[i]=(Math.exp(Math.min(Math.max(sd,0),60)/30)-lo)/(hi-lo+1e-9);S.stream[i]=(raw.stream[i>>3]>>(7-(i&7)))&1}
    gradPrep();
    return {h:Hd,w:Wd,haz0:S.haz0}}
  /* gradient-aware routing inputs: 3x3 mean elevation, and the depth a bridge/fill must span (13x13 grey closing minus mean, in 30 m cells) */
  function sep(a,k,fn){var o=new Float32Array(N),h=k>>1,i,r,c,j,v,rr,cc;
    for(r=0;r<Hd;r++)for(c=0;c<Wd;c++){v=fn===0?0:(fn>0?-1e30:1e30);for(j=-h;j<=h;j++){cc=Math.min(Math.max(c+j,0),Wd-1);var x=a[r*Wd+cc];v=fn===0?v+x:(fn>0?Math.max(v,x):Math.min(v,x))}o[r*Wd+c]=fn===0?v/k:v}
    var o2=new Float32Array(N);
    for(r=0;r<Hd;r++)for(c=0;c<Wd;c++){v=fn===0?0:(fn>0?-1e30:1e30);for(j=-h;j<=h;j++){rr=Math.min(Math.max(r+j,0),Hd-1);var y=o[rr*Wd+c];v=fn===0?v+y:(fn>0?Math.max(v,y):Math.min(v,y))}o2[r*Wd+c]=fn===0?v/k:v}
    return o2}
  function gradPrep(){S.zs=sep(S.z,3,0);var d=sep(S.zs,13,1),cl=sep(d,13,-1);S.gd=new Float32Array(N);for(var i=0;i<N;i++)S.gd[i]=Math.max(cl[i]-S.zs[i],0)/30}
  var GRAD={g_des:0.08,hard_g:0.10,hard_w:300,gw:0.5};
  function pmap(delta){var key='p'+delta.toFixed(4);if(cache[key])return cache[key];var p=new Float32Array(N);for(var i=0;i<N;i++)p[i]=sig(lg(S.haz0[i])+delta);cache[key]=p;return p}
  function rsfCell(){if(cache.rsf)return cache.rsf;var R=P.rsf,c=new Float32Array(N),ms=R.full_mean_std,k=R.coef,mu=R.mu,sd=R.sd,li=R.lc_idx;
    for(var i=0;i<N;i++){var z=k[0]*(S.slope[i]/30-mu[0])/sd[0]+k[1]*(S.ns[i]-mu[1])/sd[1]+k[2]*(S.rel[i]-mu[2])/sd[2]+k[3]*(S.ridge[i]-mu[3])/sd[3]+k[4]*(S.valley[i]-mu[4])/sd[4];
      for(var j=0;j<li.length;j++){var f=S.lc[i]===li[j]?1:0;z+=k[5+j]*(f-mu[5+j])/sd[5+j]}
      c[i]=Math.exp(-(z-ms[0])/ms[1])}
    cache.rsf=c;return c}
  function lifeCell(delta){var key='l'+delta.toFixed(4);if(cache[key])return cache[key];var R=P.rates,pv=P.pv,KM=P.KM,p=pmap(delta),c=new Float32Array(N),base=KM*(R.cBase+R.mAnn*pv+R.cUser*pv*R.traffic),k=KM*R.rho*pv*(R.rEv+R.cClose);
    for(var i=0;i<N;i++)c[i]=base+k*p[i];cache[key]=c;return c}
  function handCell(delta,zero){var key='h'+delta.toFixed(4)+zero;if(cache[key])return cache[key];var H=P.hand,p=pmap(delta),c=new Float32Array(N);
    for(var i=0;i<N;i++){c[i]=zero?1e-3:H.w_slope*S.constr[i]+H.w_lsm*p[i]+H.w_ridge*S.ridge[i]+H.w_valley*S.valley[i]+H.w_stream*S.ns[i]+H.w_relief*S.rel[i]+H.w_len+1e-3+H.slope_w*Math.max(S.slope[i]-H.slope_cut,0)/10}
    cache[key]=c;return c}
  function setup(method,delta){var r=setup0(method,delta);return gradify(r,method)}
  function gradify(r,method){if(method==='Shortest'){r.par.g_des=0;r.useZs=false;return r}
    var f=(method==='Lifecycle-optimal (A2)'||method==='Climate-robust')?P.med_life_static:1,key='g'+method+f+(method==='Climate-robust'?'_'+HW+'_'+ROB:''),c=r.cell;
    if(!cache[key]){var o=new Float32Array(N);for(var i=0;i<N;i++)o[i]=c[i]+GRAD.gw*f*S.gd[i];cache[key]=o}
    r.cell=cache[key];r.par.g_des=GRAD.g_des;r.par.hard_g=GRAD.hard_g;r.par.hard_w=GRAD.hard_w*f;r.useZs=true;return r}
  /* climate-robust: lifecycle cost with the hazard term evaluated on the extreme scenario and weighted HW times (risk aversion; HW=10 is the 'hazard weight x10' alternative of A2) */
  var HW=10;
  function robustCell(){var key='r'+ROB.toFixed(4)+'_'+HW;if(cache[key])return cache[key];var R=P.rates,pv=P.pv,KM=P.KM,p=pmap(ROB),c=new Float32Array(N),base=KM*(R.cBase+R.mAnn*pv+R.cUser*pv*R.traffic),k=HW*KM*R.rho*pv*(R.rEv+R.cClose);
    for(var i=0;i<N;i++)c[i]=base+k*p[i];cache[key]=c;return c}
  function setup0(method,delta){
    if(method==='Climate-robust'){var LQ=P.life;return {cell:robustCell(),par:{grade_w:LQ.grade_w,soft:LQ.soft_grade,hard_g:LQ.hard_grade,hard_w:LQ.hard_w,earth_w:LQ.earth_w,cross:LQ.cross_pen}}}
    var B=P.base,LP=P.life;
    if(method==='Shortest')return {cell:handCell(delta,true),par:{grade_w:0,soft:B.soft_grade,hard_g:B.hard_grade,hard_w:0,earth_w:0,cross:0}};
    if(method==='Hand-set weights')return {cell:handCell(delta,false),par:{grade_w:B.grade_w,soft:B.soft_grade,hard_g:B.hard_grade,hard_w:B.hard_w,earth_w:B.earth_w,cross:B.cross_pen}};
    if(method==='Learned (A1)')return {cell:rsfCell(),par:{grade_w:B.grade_w,soft:B.soft_grade,hard_g:B.hard_grade,hard_w:B.hard_w,earth_w:B.earth_w,cross:B.cross_pen}};
    if(method==='Lifecycle-optimal (A2)')return {cell:lifeCell(delta),par:{grade_w:LP.grade_w,soft:LP.soft_grade,hard_g:LP.hard_grade,hard_w:LP.hard_w,earth_w:LP.earth_w,cross:LP.cross_pen}};
    if(method==='Blend 50%'){var key='b'+delta.toFixed(4);var f=0.5/P.med_life_static,g=0.5/P.med_rsf;
      if(!cache[key]){var l=lifeCell(delta),r=rsfCell(),c=new Float32Array(N);for(var i=0;i<N;i++)c[i]=f*l[i]+g*r[i];cache[key]=c}
      return {cell:cache[key],par:{grade_w:LP.grade_w*f,soft:LP.soft_grade,hard_g:LP.hard_grade,hard_w:LP.hard_w*f,earth_w:LP.earth_w*f,cross:LP.cross_pen*f}}}
    throw new Error('unknown method '+method)}
  /* binary heap with lazy deletion */
  var hk=new Float64Array(1<<16),hv=new Int32Array(1<<16),hn=0;
  function push(k,v){if(hn>=hk.length){var a=new Float64Array(hk.length*2),b=new Int32Array(hk.length*2);a.set(hk);b.set(hv);hk=a;hv=b}var i=hn++;while(i>0){var p=(i-1)>>1;if(hk[p]<=k)break;hk[i]=hk[p];hv[i]=hv[p];i=p}hk[i]=k;hv[i]=v}
  function pop(){var rk=hk[0],rv=hv[0],k=hk[--hn],v=hv[hn],i=0;while(true){var l=2*i+1;if(l>=hn)break;var r=l+1,m=(r<hn&&hk[r]<hk[l])?r:l;if(hk[m]>=k)break;hk[i]=hk[m];hv[i]=hv[m];i=m}hk[i]=k;hv[i]=v;popK=rk;return rv}
  var popK=0;
  function dijkstra(cell,par,s,t,margin,useZs){
    var sr=(s/Wd)|0,sc=s%Wd,tr=(t/Wd)|0,tc=t%Wd,r0=Math.max(Math.min(sr,tr)-margin,0),r1=Math.min(Math.max(sr,tr)+margin,Hd-1),c0=Math.max(Math.min(sc,tc)-margin,0),c1=Math.min(Math.max(sc,tc)+margin,Wd-1);
    var dist=new Float64Array(N).fill(1e30),pred=new Int32Array(N).fill(-1),done=new Uint8Array(N),z=useZs?S.zs:S.z,ts=S.ts,st=S.stream;
    hn=0;dist[s]=0;push(0,s);
    while(hn>0){var u=pop(),d=popK;if(done[u])continue;done[u]=1;if(u===t)break;var ur=(u/Wd)|0,uc=u-ur*Wd;
      for(var k=0;k<8;k++){var vr=ur+DY[k],vc=uc+DX[k];if(vr<r0||vr>r1||vc<c0||vc>c1)continue;var v=vr*Wd+vc;if(done[v])continue;
        var dc=(DY[k]===0||DX[k]===0)?1:1.4142135623730951,g=Math.abs(z[v]-z[u])/(dc*30),pen=par.grade_w*Math.max(g-par.soft,0)+par.hard_w*Math.max(g-par.hard_g,0),tsm=0.5*(ts[u]+ts[v]);
        pen+=par.earth_w*Math.sqrt(Math.max(tsm*tsm-g*g,0));var dce=dc;if(par.g_des>0){var dl=Math.abs(z[v]-z[u])/(par.g_des*30);if(dl>dce)dce=dl}var w=(0.5*(cell[u]+cell[v])+pen)*dce;if(st[v]&&!st[u])w+=par.cross;var nd=d+w;
        if(nd<dist[v]){dist[v]=nd;pred[v]=u;push(nd,v)}}}
    if(dist[t]>=1e29)return null;var path=[t],u2=t;while(u2!==s){u2=pred[u2];path.push(u2)}return path.reverse()}
  function rc(x,y){return [Math.min(Math.max(Math.floor((G.y0-y)/G.res),0),Hd-1),Math.min(Math.max(Math.floor((x-G.x0)/G.res),0),Wd-1)]}
  function cellXY(n){var r=(n/Wd)|0,c=n-r*Wd;return [G.x0+(c+.5)*G.res,G.y0-(r+.5)*G.res]}
  function resample(xy,step){var n=xy.length,s=[0];for(var i=1;i<n;i++)s.push(s[i-1]+Math.hypot(xy[i][0]-xy[i-1][0],xy[i][1]-xy[i-1][1]));var tot=s[n-1];if(tot<step)return [xy[0],xy[n-1]];
    var out=[],j=0;for(var t=0;t<tot;t+=step){while(j<n-2&&s[j+1]<t)j++;var f=(s[j+1]-s[j])>0?(t-s[j])/(s[j+1]-s[j]):0;out.push([xy[j][0]+f*(xy[j+1][0]-xy[j][0]),xy[j][1]+f*(xy[j+1][1]-xy[j][1])])}out.push(xy[n-1]);return out}
  /* same quantities as a2_lifecycle.path_metrics + lifecycle, E = 1 */
  function evaluate(xy,delta){
    var pts=resample(xy,30),p=pmap(delta),R=P.rates,pv=P.pv,SOFT=0.06,HARD=0.25,n=pts.length,r=[],c=[];
    for(var i=0;i<n;i++){var q=rc(pts[i][0],pts[i][1]);r.push(q[0]);c.push(q[1])}
    var len=0,earth=0,cross=0,gex=0,hex=0,hz=0,sumP=0,half=0,maxg=0;
    for(var i=1;i<n;i++){var step=Math.max(Math.hypot(pts[i][0]-pts[i-1][0],pts[i][1]-pts[i-1][1]),1e-6),a=r[i-1]*Wd+c[i-1],b=r[i]*Wd+c[i],g=Math.abs(S.z[b]-S.z[a])/step,t=S.ts[b];
      len+=step;earth+=Math.sqrt(Math.max(t*t-g*g,0))*step;if(S.stream[b]&&!S.stream[a])cross++;gex+=Math.max(g-SOFT,0)*step;hex+=Math.max(g-HARD,0)*step;hz+=p[b]*step;sumP+=p[b];if(p[b]>0.5)half+=step}
    for(var i=3;i<n;i++){var a3=r[i-3]*Wd+c[i-3],b3=r[i]*Wd+c[i],d3=Math.hypot(pts[i][0]-pts[i-3][0],pts[i][1]-pts[i-3][1]);if(d3>1){var g3=Math.abs(S.zs[b3]-S.zs[a3])/d3;if(g3>maxg)maxg=g3}}
    var m={length_km:len/1000,earthwork_index:earth/1000,stream_crossings:cross,grade_excess_km:gex/1000,hard_excess_km:hex/1000,hz_km:hz/1000,mean_p:sumP/Math.max(n-1,1),km_p_gt_half:half/1000,max_grade:maxg};
    var ev=R.rho*m.hz_km,build=R.cBase*m.length_km+R.cEarth*m.earthwork_index+R.cStruct*m.stream_crossings+R.cGrade*m.grade_excess_km+R.cHard*m.hard_excess_km,maint=R.mAnn*m.length_km*pv,repair=ev*pv*R.rEv,closure=R.rho*m.hz_km*pv*R.cClose,user=R.cUser*(m.length_km+R.kUserGrade*m.grade_excess_km)*pv*R.traffic;
    m.cost={build:build,maint:maint,repair:repair,closure:closure,user:user,total:build+maint+repair+closure+user,events:ev};return m}
  /* plan(method, startXY, goalXY, delta, margin) -> {pts:[[x,y]...], metrics} or null */
  var ROB=3.08; /* logit shift of the extreme scenario (99th-percentile day); set by the console */
  function plan(method,a,b,delta,margin){var s=rc(a[0],a[1]),t=rc(b[0],b[1]),si=s[0]*Wd+s[1],ti=t[0]*Wd+t[1],su=setup(method,delta),path=dijkstra(su.cell,su.par,si,ti,margin||60,su.useZs);if(!path)path=dijkstra(su.cell,su.par,si,ti,Math.max(Hd,Wd),su.useZs);if(!path)return null;
    var xy=path.map(cellXY);return {pts:xy,metrics:evaluate(xy,delta)}}
  function inside(x,y){return x>=G.x0&&x<G.x0+Wd*G.res&&y<=G.y0&&y>G.y0-Hd*G.res}
  return {init:init,plan:plan,evaluate:evaluate,inside:inside,grid:function(){return G},hazard:function(){return S.haz0},setRobust:function(d){ROB=d},setHW:function(h){HW=h},methods:['Shortest','Hand-set weights','Learned (A1)','Lifecycle-optimal (A2)','Blend 50%','Climate-robust']};
})();
if(typeof module!=='undefined')module.exports=LiveCore;
