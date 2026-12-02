// Nonogram solver: exact line propagation (DP over block placements) plus
// sum-product belief propagation between row and column factors. Cells BP is
// confident about are fixed in a batch, then a belief-ordered DFS with exact
// propagation finishes the rest; weaker batches and a fresh BP restart are
// fallbacks. Grid cells: 0 unknown, 1 filled, 2 empty.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const NEG = -1e18;
const lse = (a, b) => {
  if (a < b) [a, b] = [b, a];
  const d = b - a;
  return d < -20 ? a : a + Math.log1p(Math.exp(d));
};

function solvePuzzle(W, H, rows, cols, deadline) {
  const lines = [];
  for (let r = 0; r < H; r++)
    lines.push({ clue: rows[r], idx: Int32Array.from({ length: W }, (_, c) => r * W + c), cross: Int32Array.from({ length: W }, (_, c) => H + c) });
  for (let c = 0; c < W; c++)
    lines.push({ clue: cols[c], idx: Int32Array.from({ length: H }, (_, r) => r * W + c), cross: Int32Array.from({ length: H }, (_, r) => r) });
  const maxN = Math.max(W, H);
  const maxM = Math.max(1, ...rows.map((a) => a.length), ...cols.map((a) => a.length));
  const can = new Uint8Array((maxN + 1) * (maxM + 1));
  const pref = new Uint8Array((maxN + 1) * (maxM + 1));
  const canFill = new Uint8Array(maxN);
  const canEmpty = new Uint8Array(maxN);
  const emptyPre = new Int32Array(maxN + 1);

  // Exact line solve: forward/backward reachability over (position, block)
  // states; a cell is forced when only one value appears in some completion.
  function lineSolve(L, g, changed) {
    const clue = L.clue, n = L.idx.length, m = clue.length, S = m + 1;
    for (let i = 0; i < n; i++) emptyPre[i + 1] = emptyPre[i] + (g[L.idx[i]] === 2 ? 1 : 0);
    const fits = (i, k) => i + clue[k] <= n && emptyPre[i + clue[k]] - emptyPre[i] === 0 &&
      (i + clue[k] === n || g[L.idx[i + clue[k]]] !== 1);
    can.fill(0, 0, (n + 1) * S);
    can[n * S + m] = 1;
    for (let i = n - 1; i >= 0; i--) for (let k = m; k >= 0; k--) {
      let v = g[L.idx[i]] !== 1 && can[(i + 1) * S + k] ? 1 : 0;
      if (!v && k < m && fits(i, k)) { const e = i + clue[k]; if (can[(e < n ? e + 1 : n) * S + k + 1]) v = 1; }
      can[i * S + k] = v;
    }
    if (!can[0]) return false;
    pref.fill(0, 0, (n + 1) * S);
    pref[0] = 1;
    for (let i = 0; i <= n; i++) for (let k = 0; k <= m; k++) {
      if (!pref[i * S + k]) continue;
      if (i < n && g[L.idx[i]] !== 1) pref[(i + 1) * S + k] = 1;
      if (k < m && i < n && fits(i, k)) { const e = i + clue[k]; pref[(e < n ? e + 1 : n) * S + k + 1] = 1; }
    }
    canFill.fill(0, 0, n);
    canEmpty.fill(0, 0, n);
    for (let i = 0; i < n; i++) for (let k = 0; k <= m; k++) {
      if (!pref[i * S + k]) continue;
      if (g[L.idx[i]] !== 1 && can[(i + 1) * S + k]) canEmpty[i] = 1;
      if (k < m && fits(i, k)) {
        const e = i + clue[k];
        if (can[(e < n ? e + 1 : n) * S + k + 1]) {
          for (let j = i; j < e; j++) canFill[j] = 1;
          if (e < n) canEmpty[e] = 1;
        }
      }
    }
    for (let i = 0; i < n; i++) {
      if (!canFill[i] && !canEmpty[i]) return false;
      if (canFill[i] !== canEmpty[i]) {
        const v = canFill[i] ? 1 : 2, cur = g[L.idx[i]];
        if (!cur) { g[L.idx[i]] = v; changed.push(L.cross[i]); }
        else if (cur !== v) return false;
      }
    }
    return true;
  }

  function propagate(g, queue) {
    const inq = new Uint8Array(lines.length), q = [...queue];
    for (const x of q) inq[x] = 1;
    while (q.length) {
      const id = q.pop();
      inq[id] = 0;
      const changed = [];
      if (!lineSolve(lines[id], g, changed)) return false;
      for (const c of changed) if (!inq[c]) { inq[c] = 1; q.push(c); }
    }
    return true;
  }
  const allLines = lines.map((_, i) => i);

  // Belief propagation: R/C hold row/column factor messages (log-odds).
  const total = rows.flat().reduce((a, b) => a + b, 0);
  const prior = Math.log(total / (W * H - total));
  const R = new Float64Array(W * H), C = new Float64Array(W * H);
  const lpf = new Float64Array(maxN), lpe = new Float64Array(maxN), pre = new Float64Array(maxN + 1);
  const alpha = new Float64Array((maxN + 1) * (maxM + 1)), beta = new Float64Array((maxN + 1) * (maxM + 1));
  const logPf = new Float64Array(maxN), logPe = new Float64Array(maxN);
  const h = new Float64Array(maxN), out = new Float64Array(maxN);
  let clamp = 10, damp = 0.5;

  // One line factor: forward-backward DP weighted by incoming log-odds h,
  // out = extrinsic message (marginal log-odds minus h) per cell.
  function lineBP(clue, n) {
    const m = clue.length, S = m + 1;
    for (let i = 0; i < n; i++) {
      const x = h[i];
      lpf[i] = -Math.log1p(Math.exp(-x));
      lpe[i] = -Math.log1p(Math.exp(x));
      pre[i + 1] = pre[i] + lpf[i];
    }
    alpha.fill(NEG, 0, (n + 1) * S);
    beta.fill(NEG, 0, (n + 1) * S);
    alpha[0] = 0;
    for (let i = 0; i <= n; i++) for (let k = 0; k <= m; k++) {
      const a = alpha[i * S + k];
      if (a === NEG) continue;
      if (i < n) { const j = (i + 1) * S + k; alpha[j] = lse(alpha[j], a + lpe[i]); }
      if (k < m && i + clue[k] <= n) {
        const e = i + clue[k], j = (e < n ? e + 1 : n) * S + k + 1;
        alpha[j] = lse(alpha[j], a + pre[e] - pre[i] + (e < n ? lpe[e] : 0));
      }
    }
    beta[n * S + m] = 0;
    for (let i = n; i >= 0; i--) for (let k = m; k >= 0; k--) {
      if (i === n && k === m) continue;
      let v = NEG;
      if (i < n && beta[(i + 1) * S + k] !== NEG) v = lse(v, lpe[i] + beta[(i + 1) * S + k]);
      if (k < m && i + clue[k] <= n) {
        const e = i + clue[k];
        if (beta[(e < n ? e + 1 : n) * S + k + 1] !== NEG)
          v = lse(v, pre[e] - pre[i] + (e < n ? lpe[e] : 0) + beta[(e < n ? e + 1 : n) * S + k + 1]);
      }
      beta[i * S + k] = v;
    }
    logPf.fill(NEG, 0, n);
    logPe.fill(NEG, 0, n);
    for (let i = 0; i < n; i++) for (let k = 0; k <= m; k++) {
      const a = alpha[i * S + k];
      if (a === NEG) continue;
      if (beta[(i + 1) * S + k] !== NEG) logPe[i] = lse(logPe[i], a + lpe[i] + beta[(i + 1) * S + k]);
      if (k < m && i + clue[k] <= n) {
        const e = i + clue[k];
        if (beta[(e < n ? e + 1 : n) * S + k + 1] !== NEG) {
          const t = a + pre[e] - pre[i] + (e < n ? lpe[e] : 0) + beta[(e < n ? e + 1 : n) * S + k + 1];
          for (let j = i; j < e; j++) logPf[j] = lse(logPf[j], t);
          if (e < n) logPe[e] = lse(logPe[e], t);
        }
      }
    }
    for (let i = 0; i < n; i++) out[i] = (logPf[i] - logPe[i]) - h[i];
  }

  function bp(g, iters) {
    for (let it = 0; it < iters; it++) {
      if (Date.now() > deadline) break;
      for (let r = 0; r < H; r++) {
        for (let c = 0; c < W; c++) { const i = r * W + c; h[c] = g[i] === 1 ? 40 : g[i] === 2 ? -40 : prior + C[i]; }
        lineBP(rows[r], W);
        for (let c = 0; c < W; c++) { const i = r * W + c; R[i] = damp * R[i] + (1 - damp) * Math.max(-clamp, Math.min(clamp, out[c])); }
      }
      for (let c = 0; c < W; c++) {
        for (let r = 0; r < H; r++) { const i = r * W + c; h[r] = g[i] === 1 ? 40 : g[i] === 2 ? -40 : prior + R[i]; }
        lineBP(cols[c], H);
        for (let r = 0; r < H; r++) { const i = r * W + c; C[i] = damp * C[i] + (1 - damp) * Math.max(-clamp, Math.min(clamp, out[r])); }
      }
    }
    const belief = new Float64Array(W * H);
    for (let i = 0; i < W * H; i++) belief[i] = prior + R[i] + C[i];
    return belief;
  }

  // DFS branching on the most confident unknown cell, exact propagation at
  // every node, node-capped so a wrong batch cannot eat the whole budget.
  let nodes = 0, nodeCap = 0;
  function dfs(g, queue, order, belief) {
    if (++nodes > nodeCap) return null;
    if ((nodes & 1023) === 0 && Date.now() > deadline) return null;
    if (!propagate(g, queue)) return null;
    let best = -1;
    for (const i of order) if (!g[i]) { best = i; break; }
    if (best < 0) return g;
    const r = (best / W) | 0, c = best % W, first = belief[best] > 0 ? 1 : 2;
    for (const v of [first, 3 - first]) {
      const g2 = Int8Array.from(g);
      g2[best] = v;
      const res = dfs(g2, [r, H + c], order, belief);
      if (res) return res;
      if (nodes > nodeCap) return null;
    }
    return null;
  }

  const g0 = new Int8Array(W * H);
  if (!propagate(g0, allLines)) return g0;
  if (g0.every((v) => v)) return g0;
  let lastBelief = null;
  // Strategy ladder: confident batch, weaker batches, pure belief DFS, then
  // a BP restart with different damping/clamp and the same ladder.
  const ladder = [
    { iters: 40, th: 2.5, cap: 1500 },
    { iters: 10, th: 4, cap: 1500 },
    { iters: 10, th: 6, cap: 3000 },
    { iters: 0, th: 1e9, cap: 60000 },
    { reset: true, iters: 60, th: 3, cap: 3000 },
    { iters: 10, th: 5, cap: 3000 },
    { iters: 0, th: 1e9, cap: 200000 },
  ];
  for (const step of ladder) {
    if (Date.now() > deadline) break;
    if (step.reset) { R.fill(0); C.fill(0); clamp = 14; damp = 0.3; }
    const belief = bp(g0, step.iters);
    lastBelief = belief;
    const g = Int8Array.from(g0);
    for (let i = 0; i < W * H; i++)
      if (!g[i] && Math.abs(belief[i]) >= step.th) g[i] = belief[i] > 0 ? 1 : 2;
    if (!propagate(g, allLines)) continue;
    const order = [...Array(W * H).keys()].sort((a, b) => Math.abs(belief[b]) - Math.abs(belief[a]));
    nodes = 0;
    nodeCap = step.cap;
    const res = dfs(g, allLines, order, belief);
    if (res) return res;
  }
  // Fallback: best guess from BP beliefs (still a well-formed grid).
  const g = Int8Array.from(g0);
  for (let i = 0; i < W * H; i++) if (!g[i]) g[i] = lastBelief && lastBelief[i] > 0 ? 1 : 2;
  return g;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const start = Date.now();
const ids = readdirSync(I).sort();
ids.forEach((id, k) => {
  const lines = readFileSync(join(I, id, 'puzzle.txt'), 'utf8').trim().split('\n');
  const [W, H] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (s) => { const a = s.trim().split(/\s+/).map(Number); return a.length === 1 && a[0] === 0 ? [] : a; };
  const rows = lines.slice(1, 1 + H).map(clue);
  const cols = lines.slice(1 + H, 1 + H + W).map(clue);
  // Share the 60s wall: reserve a slice for each remaining puzzle.
  const deadline = start + 52000 - (ids.length - k - 1) * 1500;
  const g = solvePuzzle(W, H, rows, cols, deadline);
  const outRows = [];
  for (let r = 0; r < H; r++) {
    let s = '';
    for (let c = 0; c < W; c++) s += g[r * W + c] === 1 ? '#' : '.';
    outRows.push(s);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), outRows.join('\n') + '\n');
});
