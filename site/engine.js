/* Routing + metrics engine. Port of src/fastroute.py and src/alignments.py (relative units, not rupees). */
(function (root) {
const RES = 30.0;
const N8 = [[-1,-1],[-1,0],[-1,1],[0,-1],[0,1],[1,-1],[1,0],[1,1]];
const N16 = N8.concat([[-2,-1],[-2,1],[2,-1],[2,1],[-1,-2],[1,-2],[-1,2],[1,2]]);
const DEFAULT = {w_slope:.5,w_lsm:.5,w_ridge:0,w_valley:0,w_stream:0,w_relief:0,w_len:0,grade_w:6,soft_grade:.06,hard_grade:.25,hard_w:40,earth_w:.5,cross_pen:3,slope_cut:30,slope_w:.2,smooth:3,nbrs:8};

/* Build typed layers from the three packed RGB arrays (H*W*3 bytes each) */
function makeData(meta, A, B, C) {
  const H = meta.H, W = meta.W, n = H * W;
  const d = {H, W, meta, slope: new Float32Array(n), lsm: new Float32Array(n), near: new Float32Array(n),
    ridge: new Float32Array(n), valley: new Float32Array(n), relief: new Float32Array(n), constr: new Float32Array(n),
    dem: new Float32Array(n), stream: new Uint8Array(n), _sm: {}};
  const span = meta.constr_hi - meta.constr_lo + 1e-9;
  for (let i = 0; i < n; i++) {
    const s = A[3*i] * 60 / 255;
    d.slope[i] = s; d.lsm[i] = A[3*i+1] / 255; d.near[i] = A[3*i+2] / 255;
    d.ridge[i] = B[3*i] / 255; d.valley[i] = B[3*i+1] / 255; d.relief[i] = B[3*i+2] / 255;
    d.constr[i] = (Math.exp(s / 30) - meta.constr_lo) / span;
    d.dem[i] = (C[3*i] * 256 + C[3*i+1]) / 10; d.stream[i] = C[3*i+2] > 127 ? 1 : 0;
  }
  return d;
}
/* Box-filtered DEM (separable, edge-reflected like scipy.ndimage.uniform_filter), cached per size */
function smoothed(d, size) {
  if (size <= 1) return d.dem;
  if (d._sm[size]) return d._sm[size];
  const H = d.H, W = d.W, h = size >> 1, tmp = new Float32Array(H * W), out = new Float32Array(H * W);
  const refl = (i, m) => { if (i < 0) i = -i - 1; if (i >= m) i = 2 * m - i - 1; return i; };
  for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) { let s = 0; for (let k = -h; k <= h; k++) s += d.dem[r*W + refl(c+k, W)]; tmp[r*W+c] = s / size; }
  for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) { let s = 0; for (let k = -h; k <= h; k++) s += tmp[refl(r+k, H)*W + c]; out[r*W+c] = s / size; }
  return d._sm[size] = out;
}
function logistic(x) { return 1 / (1 + Math.exp(-x)); }
/* rainfall scenario: shifts the susceptibility in logit space (illustrative sensitivity, not a trained rainfall model) */
function adjustedLsm(d, mult, beta) {
  if (Math.abs(mult - 1) < 1e-6) return d.lsm;
  const key = 'lsm_' + mult.toFixed(3) + '_' + beta; if (d._sm[key]) return d._sm[key];
  const out = new Float32Array(d.lsm.length), sh = beta * Math.log(mult);
  for (let i = 0; i < out.length; i++) { const p = Math.min(Math.max(d.lsm[i], 1e-3), 1 - 1e-3); out[i] = logistic(Math.log(p / (1 - p)) + sh); }
  return d._sm[key] = out;
}
/* binary min-heap on (key, node) with typed arrays */
class Heap { constructor(cap) { this.k = new Float64Array(cap); this.v = new Int32Array(cap); this.n = 0; }
  push(key, val) { if (this.n >= this.k.length) { const k2 = new Float64Array(this.k.length*2), v2 = new Int32Array(this.v.length*2); k2.set(this.k); v2.set(this.v); this.k = k2; this.v = v2; }
    let i = this.n++; const k = this.k, v = this.v;
    while (i > 0) { const p = (i - 1) >> 1; if (k[p] <= key) break; k[i] = k[p]; v[i] = v[p]; i = p; } k[i] = key; v[i] = val; }
  pop() { const k = this.k, v = this.v, rk = k[0], rv = v[0]; const lk = k[--this.n], lv = v[this.n]; let i = 0;
    for (;;) { let c = 2*i + 1; if (c >= this.n) break; if (c + 1 < this.n && k[c+1] < k[c]) c++; if (k[c] >= lk) break; k[i] = k[c]; v[i] = v[c]; i = c; }
    k[i] = lk; v[i] = lv; this.popKey = rk; return rv; } }

/* opts: {lsm: Float32Array (scenario hazard), blocked: Uint8Array|null (full-grid mask), margin} -> {path:[[r,c]...], cost} | null */
function route(d, start, goal, params, opts) {
  opts = opts || {}; const P = Object.assign({}, DEFAULT, params || {});
  const margin = opts.margin || 70, lsm = opts.lsm || d.lsm, H0 = d.H, W0 = d.W;
  const r0 = Math.max(Math.min(start[0], goal[0]) - margin, 0), r1 = Math.min(Math.max(start[0], goal[0]) + margin + 1, H0);
  const c0 = Math.max(Math.min(start[1], goal[1]) - margin, 0), c1 = Math.min(Math.max(start[1], goal[1]) + margin + 1, W0);
  const H = r1 - r0, W = c1 - c0, N = H * W, z0 = smoothed(d, P.smooth | 0);
  const z = new Float32Array(N), ts = new Float32Array(N), cell = new Float32Array(N), st = new Uint8Array(N), blk = new Uint8Array(N);
  for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) {
    const i = r * W + c, g = (r0 + r) * W0 + (c0 + c), s = d.slope[g];
    z[i] = z0[g]; ts[i] = Math.tan(s * Math.PI / 180); st[i] = d.stream[g];
    cell[i] = P.w_slope * d.constr[g] + P.w_lsm * lsm[g] + P.w_ridge * d.ridge[g] + P.w_valley * d.valley[g] + P.w_stream * d.near[g] + P.w_relief * d.relief[g] + P.w_len + 1e-3
      + P.slope_w * Math.max(s - P.slope_cut, 0) / 10;
    if (opts.blocked && opts.blocked[g]) blk[i] = 1;
  }
  const nb = (P.nbrs | 0) === 16 ? N16 : N8, dist = new Float64Array(N).fill(Infinity), pred = new Int32Array(N).fill(-1), done = new Uint8Array(N);
  const s = (start[0] - r0) * W + (start[1] - c0), t = (goal[0] - r0) * W + (goal[1] - c0);
  if (blk[s] || blk[t]) return null;
  const heap = new Heap(1 << 16); dist[s] = 0; heap.push(0, s);
  const steps = nb.map(([dy, dx]) => { const dc = Math.hypot(dy, dx); return {dy, dx, dc, step: dc * RES}; });
  while (heap.n) {
    const u = heap.pop(), du = heap.popKey; if (done[u]) continue; done[u] = 1; if (u === t) break;
    const ur = (u / W) | 0, uc = u - ur * W;
    for (let k = 0; k < steps.length; k++) {
      const S = steps[k], vr = ur + S.dy, vc = uc + S.dx; if (vr < 0 || vr >= H || vc < 0 || vc >= W) continue;
      const v = vr * W + vc; if (done[v] || blk[v]) continue;
      const g = Math.abs(z[v] - z[u]) / S.step;
      let pen = P.grade_w * Math.max(g - P.soft_grade, 0) + P.hard_w * Math.max(g - P.hard_grade, 0);
      const tsm = 0.5 * (ts[u] + ts[v]); pen += P.earth_w * Math.sqrt(Math.max(tsm * tsm - g * g, 0));
      const w = (0.5 * (cell[u] + cell[v]) + pen) * S.dc + (st[v] && !st[u] ? P.cross_pen : 0);
      const nd = du + w; if (nd < dist[v]) { dist[v] = nd; pred[v] = u; heap.push(nd, v); }
    }
  }
  if (!isFinite(dist[t])) return null;
  const path = []; for (let u = t; u !== -1; u = pred[u]) path.push([r0 + ((u / W) | 0), c0 + (u % W)]);
  path.reverse(); return {path, cost: dist[t]};
}

/* Port of alignments.metrics (subset). path = [[r,c]...]. */
function conv(a, k) { const out = []; for (let i = 0; i + k <= a.length; i++) { let s = 0; for (let j = 0; j < k; j++) s += a[i+j]; out.push(s / k); } return out; }
function metrics(d, path, lsm) {
  lsm = lsm || d.lsm; const W = d.W, n = path.length, z = path.map(p => d.dem[p[0]*W+p[1]]);
  const step = [], grade = []; for (let i = 1; i < n; i++) { const s = Math.hypot(path[i][0]-path[i-1][0], path[i][1]-path[i-1][1]) * RES; step.push(s); grade.push(Math.abs(z[i]-z[i-1]) / s); }
  const k = 5, cum = [0]; step.forEach(s => cum.push(cum[cum.length-1] + s));
  const wz = n > k ? conv(z, k) : z, wd = n > k ? conv(cum, k) : cum, wg = [];
  for (let i = 1; i < wz.length; i++) wg.push(Math.abs(wz[i]-wz[i-1]) / Math.max(wd[i]-wd[i-1], 1e-6));
  const sum = a => a.reduce((x, y) => x + y, 0), km = Math.max(sum(step) / 1000, 1e-6);
  let rise = 0; for (let i = 1; i < n; i++) rise += Math.max(z[i]-z[i-1], 0);
  let hi = 0, earth = 0, cross = 0, over8 = 0, ls = 0, gx = 0, hx = 0;
  for (let i = 0; i < n; i++) ls += lsm[path[i][0]*W+path[i][1]];
  for (let i = 1; i < n; i++) {
    const g = path[i][0]*W+path[i][1], pg = path[i-1][0]*W+path[i-1][1];
    if (lsm[g] > 0.5) hi += step[i-1];
    const t = Math.tan(d.slope[g] * Math.PI / 180); earth += Math.sqrt(Math.max(t*t - grade[i-1]*grade[i-1], 0)) * step[i-1];
    if (d.stream[g] && !d.stream[pg]) cross++;
    gx += Math.max(grade[i-1] - 0.06, 0) * step[i-1]; hx += Math.max(grade[i-1] - 0.25, 0) * step[i-1];
  }
  for (let i = 0; i < wg.length && i < step.length; i++) if (wg[i] > 0.08) over8 += step[i];
  /* sharp bends: heading change > 60 deg within ~5 steps on a 5-point smoothed track */
  let bends = 0;
  if (n > k + 6) {
    const xs = conv(path.map(p => p[1] * RES), k), ys = conv(path.map(p => p[0] * RES), k); const ang = [];
    for (let i = 1; i < xs.length; i++) { let a = Math.atan2(ys[i]-ys[i-1], xs[i]-xs[i-1]); if (ang.length) { while (a - ang[ang.length-1] > Math.PI) a -= 2*Math.PI; while (a - ang[ang.length-1] < -Math.PI) a += 2*Math.PI; } ang.push(a); }
    let prev = false; for (let i = 5; i < ang.length; i++) { const hot = Math.abs(ang[i] - ang[i-5]) > Math.PI / 3; if (hot && !prev) bends++; prev = hot; }
  }
  return {length_km: km, mean_susceptibility: ls / n, km_high_risk: hi / 1000, km_over_8: over8 / 1000, max_grade_150m: 100 * Math.max(0, ...wg),
          rise_m: rise, earthwork_index: earth / 1000, grade_excess_km: gx / 1000, hard_excess_km: hx / 1000, stream_crossings: cross, sharp_bends: bends, step_km: step.map(s => s / 1000)};
}
/* Lifecycle model, relative units. R = rates object. Hazard-to-event conversion (rho) is an ASSUMPTION to be calibrated on damage records. */
const RATES = {cGrade: 150, cBase: 10, cEarth: 40, cStruct: 5, mAnn: 0.2, rho: 0.1, rEv: 3, cClose: 1, disc: 0.08, years: 30};
function pvFactor(r, T) { return r <= 0 ? T : (1 - Math.pow(1 + r, -T)) / r; }
function lifecycle(d, path, lsm, R, m) {
  R = Object.assign({}, RATES, R); lsm = lsm || d.lsm; m = m || metrics(d, path, lsm);
  const pv = pvFactor(R.disc, R.years), W = d.W; let hz = 0;
  for (let i = 1; i < path.length; i++) hz += lsm[path[i][0]*W+path[i][1]] * m.step_km[i-1];
  const build = R.cBase * m.length_km + R.cEarth * m.earthwork_index + R.cStruct * m.stream_crossings + R.cGrade * m.grade_excess_km + 1500 * m.hard_excess_km;
  const maint = R.mAnn * m.length_km * pv;
  const events = R.rho * hz, repair = events * pv * R.rEv, closure = events * pv * R.cClose;
  const total = build + maint + repair + closure;
  const tot = f => build + R.mAnn * m.length_km * pv + R.rho * f * hz * pv * (R.rEv + R.cClose);
  return {build, maint, repair, closure, total, events_per_year: events, low: tot(0.5), high: tot(2), pv};
}
/* Parameters of the router that minimise the lifecycle objective itself (cell cost = lifecycle cost per cell) */
function lifeParams(R) {
  R = Object.assign({}, RATES, R); const KM = RES / 1000, pv = pvFactor(R.disc, R.years);
  return {w_slope: 0, w_lsm: KM * R.rho * pv * (R.rEv + R.cClose), w_ridge: 0, w_valley: 0, w_stream: 0, w_relief: 0, w_len: KM * (R.cBase + R.mAnn * pv),
          grade_w: KM * R.cGrade, soft_grade: .06, hard_grade: .25, hard_w: KM * 1500, earth_w: KM * R.cEarth, cross_pen: R.cStruct, slope_cut: 90, slope_w: 0, smooth: 1, nbrs: 8};
}
/* corridor agreement (port of f1_corridor); both inputs are [[x,y]...] in metres on the same axes */
function densify(xy, step) { const out = [xy[0]]; for (let i = 1; i < xy.length; i++) { const a = xy[i-1], b = xy[i], n = Math.max(Math.floor(Math.hypot(b[0]-a[0], b[1]-a[1]) / step), 1); for (let k = 1; k <= n; k++) out.push([a[0]+(b[0]-a[0])*k/n, a[1]+(b[1]-a[1])*k/n]); } return out; }
function within(A, B, tol) { const cell = tol, map = new Map(), key = (x, y) => Math.floor(x/cell) + ',' + Math.floor(y/cell);
  B.forEach(p => { const k = key(p[0], p[1]); (map.get(k) || map.set(k, []).get(k)).push(p); }); let hit = 0;
  A.forEach(p => { const cx = Math.floor(p[0]/cell), cy = Math.floor(p[1]/cell); let ok = false;
    for (let i = -1; i <= 1 && !ok; i++) for (let j = -1; j <= 1 && !ok; j++) { const l = map.get((cx+i) + ',' + (cy+j)); if (l) for (const q of l) if (Math.hypot(p[0]-q[0], p[1]-q[1]) <= tol) { ok = true; break; } }
    if (ok) hit++; }); return hit / A.length; }
function f1Corridor(pred, real, tol) { const a = densify(pred, 15), b = densify(real, 15), P = within(a, b, tol), R = within(b, a, tol); return {precision: P, recall: R, f1: P + R === 0 ? 0 : 2 * P * R / (P + R)}; }

const E = {RES, DEFAULT, RATES, makeData, smoothed, adjustedLsm, route, metrics, lifecycle, lifeParams, f1Corridor, pvFactor};
if (typeof module !== 'undefined') module.exports = E; else root.Engine = E;
})(this);
