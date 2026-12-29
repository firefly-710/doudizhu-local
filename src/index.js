'use strict';
// Dou Dizhu self-play RL training from scratch (pure JS, no deps).
// Policy: shared MLP scoring each legal move, trained with REINFORCE + Adam.
const http = require('http');
const fs = require('fs');
const path = require('path');

const PORT = process.env.SERVER_PORT || process.env.PORT || 25852;
const BENCH_SECONDS = parseInt(process.env.BENCH_SECONDS || '0', 10);
const EVAL_EVERY = parseInt(process.env.EVAL_EVERY || '250', 10);
const CKPT = process.env.CKPT ? path.resolve(process.env.CKPT) : path.join(__dirname, 'ckpt.json');

// ---------- Cards & moves ----------
// ranks: 3..14 (3-10,J,Q,K,A), 15 = "2", 16 = small joker, 17 = big joker
const T = { PASS:0, SINGLE:1, PAIR:2, TRIPLE:3, TRIPLE1:4, TRIPLE2:5, STRAIGHT:6, PAIRST:7, PLANE:8, PLANE1:9, PLANE2:10, FOUR2:11, FOUR22:12, BOMB:13, ROCKET:14 };
const NTYPES = 15;

function beats(a, b) {
  if (a.t === T.ROCKET) return true;
  if (b.t === T.ROCKET) return false;
  if (a.t === T.BOMB && b.t !== T.BOMB) return true;
  if (b.t === T.BOMB) return false;
  if (a.t !== b.t) return false;
  if (a.t === T.STRAIGHT || a.t === T.PAIRST || a.t === T.PLANE || a.t === T.PLANE1 || a.t === T.PLANE2) {
    return a.len === b.len && a.rank > b.rank;
  }
  return a.rank > b.rank;
}

function genMoves(c, last) {
  const moves = [];
  const add = (use, t, rank, len) => {
    let n = 0; for (const [, k] of use) n += k;
    moves.push({ t, rank, len: len || 1, n, use });
  };
  const singles = [], pairs = [], triples = [], quads = [];
  for (let r = 3; r <= 17; r++) {
    if (c[r] >= 1) singles.push(r);
    if (c[r] >= 2 && r <= 15) pairs.push(r);
    if (c[r] >= 3 && r <= 15) triples.push(r);
    if (c[r] >= 4 && r <= 15) quads.push(r);
  }
  for (const r of singles) add([[r, 1]], T.SINGLE, r);
  for (const r of pairs) add([[r, 2]], T.PAIR, r);
  for (const r of triples) add([[r, 3]], T.TRIPLE, r);
  for (const r of quads) add([[r, 4]], T.BOMB, r);
  if (c[16] && c[17]) add([[16, 1], [17, 1]], T.ROCKET, 17);
  // triple + single / pair (limit wing choices to lowest few + jokers)
  for (const r of triples) {
    const ss = singles.filter(s => s !== r);
    const sPick = [...new Set([...ss.slice(0, 4), ...ss.filter(s => s >= 16)])];
    for (const s of sPick) add([[r, 3], [s, 1]], T.TRIPLE1, r);
    const pp = pairs.filter(p => p !== r).slice(0, 4);
    for (const p of pp) add([[r, 3], [p, 2]], T.TRIPLE2, r);
  }
  // four + two singles / two pairs
  for (const r of quads) {
    const ss = singles.filter(s => s !== r);
    let cnt = 0;
    for (let i = 0; i < ss.length && cnt < 10; i++) for (let j = i + 1; j < ss.length && cnt < 10; j++, cnt++)
      add([[r, 4], [ss[i], 1], [ss[j], 1]], T.FOUR2, r);
    const pp = pairs.filter(p => p !== r);
    cnt = 0;
    for (let i = 0; i < pp.length && cnt < 10; i++) for (let j = i + 1; j < pp.length && cnt < 10; j++, cnt++)
      add([[r, 4], [pp[i], 2], [pp[j], 2]], T.FOUR22, r);
  }
  // straights (ranks 3..14)
  for (let s = 3; s <= 10; s++) {
    if (!c[s]) continue;
    for (let e = s; e <= 14 && c[e] >= 1; e++) {
      const len = e - s + 1;
      if (len >= 5) { const use = []; for (let r = s; r <= e; r++) use.push([r, 1]); add(use, T.STRAIGHT, e, len); }
    }
  }
  // pair straights
  for (let s = 3; s <= 12; s++) {
    if (c[s] < 2) continue;
    for (let e = s; e <= 14 && c[e] >= 2; e++) {
      const len = e - s + 1;
      if (len >= 3) { const use = []; for (let r = s; r <= e; r++) use.push([r, 2]); add(use, T.PAIRST, e, len); }
    }
  }
  // planes (consecutive triples, ranks 3..14)
  for (let s = 3; s <= 13; s++) {
    if (c[s] < 3) continue;
    for (let e = s; e <= 14 && c[e] >= 3; e++) {
      const len = e - s + 1;
      if (len < 2) continue;
      const base = []; for (let r = s; r <= e; r++) base.push([r, 3]);
      add(base, T.PLANE, e, len);
      const wingS = singles.filter(r => r < s || r > e);
      if (wingS.length >= len) {
        const use = base.concat(wingS.slice(0, len).map(r => [r, 1]));
        add(use, T.PLANE1, e, len);
      }
      const wingP = pairs.filter(r => r < s || r > e);
      if (wingP.length >= len) {
        const use = base.concat(wingP.slice(0, len).map(r => [r, 2]));
        add(use, T.PLANE2, e, len);
      }
    }
  }
  if (last) {
    const out = moves.filter(m => beats(m, last));
    out.push({ t: T.PASS, rank: 0, len: 0, n: 0, use: [] });
    return out;
  }
  return moves;
}

function handCount(c) { let n = 0; for (let r = 3; r <= 17; r++) n += c[r]; return n; }

function deal() {
  const deck = [];
  for (let r = 3; r <= 15; r++) for (let k = 0; k < 4; k++) deck.push(r);
  deck.push(16, 17);
  for (let i = deck.length - 1; i > 0; i--) { const j = (Math.random() * (i + 1)) | 0; [deck[i], deck[j]] = [deck[j], deck[i]]; }
  const hands = [new Int8Array(18), new Int8Array(18), new Int8Array(18)];
  for (let i = 0; i < 51; i++) hands[i % 3][deck[i]]++;
  return { hands, bottom: [deck[51], deck[52], deck[53]] };
}

// ---------- Policy network ----------
// shared input: hand(15) + ctx(8) = 23 ; candidate input: onehot(15)+5 = 20
const IN_S = 23, IN_C = 20, H = 64;
const P = {}; // params
function rnd(scale) { return (Math.random() * 2 - 1) * scale; }
function initParams() {
  P.W1s = new Float32Array(IN_S * H); P.W1c = new Float32Array(IN_C * H);
  P.b1 = new Float32Array(H); P.W2 = new Float32Array(H * H); P.b2 = new Float32Array(H);
  P.W3 = new Float32Array(H); P.b3 = new Float32Array(1);
  const s1 = Math.sqrt(2 / (IN_S + IN_C + H)), s2 = Math.sqrt(2 / (2 * H));
  for (let i = 0; i < P.W1s.length; i++) P.W1s[i] = rnd(s1);
  for (let i = 0; i < P.W1c.length; i++) P.W1c[i] = rnd(s1);
  for (let i = 0; i < P.W2.length; i++) P.W2[i] = rnd(s2);
  for (let i = 0; i < P.W3.length; i++) P.W3[i] = rnd(Math.sqrt(2 / H));
}
initParams();
const G = {}; for (const k in P) G[k] = new Float32Array(P[k].length);
const M1 = {}, M2 = {}; for (const k in P) { M1[k] = new Float32Array(P[k].length); M2[k] = new Float32Array(P[k].length); }
let adamT = 0;
function adamStep(lr) {
  adamT++;
  const b1 = 0.9, b2 = 0.999, eps = 1e-8;
  let norm = 0; for (const k in G) for (let i = 0; i < G[k].length; i++) norm += G[k][i] * G[k][i];
  norm = Math.sqrt(norm);
  const clip = norm > 5 ? 5 / norm : 1;
  for (const k in P) {
    const p = P[k], g = G[k], m = M1[k], v = M2[k];
    for (let i = 0; i < p.length; i++) {
      const gi = g[i] * clip;
      m[i] = b1 * m[i] + (1 - b1) * gi;
      v[i] = b2 * v[i] + (1 - b2) * gi * gi;
      const mh = m[i] / (1 - Math.pow(b1, adamT));
      const vh = v[i] / (1 - Math.pow(b2, adamT));
      p[i] -= lr * mh / (Math.sqrt(vh) + eps);
    }
    g.fill(0);
  }
}

// forward for one turn: returns {scores, h1s, h2s} for all candidates
function forwardTurn(xs, cands) {
  const n = cands.length;
  const pre = new Float32Array(H);
  for (let j = 0; j < H; j++) {
    let s = P.b1[j];
    for (let i = 0; i < IN_S; i++) s += xs[i] * P.W1s[i * H + j];
    pre[j] = s;
  }
  const h1s = new Float32Array(n * H), h2s = new Float32Array(n * H), scores = new Float32Array(n);
  for (let ci = 0; ci < n; ci++) {
    const cd = cands[ci];
    const h1 = h1s.subarray(ci * H, ci * H + H);
    for (let j = 0; j < H; j++) {
      let s = pre[j] + P.W1c[cd.t * H + j]
        + cd.rankF * P.W1c[15 * H + j] + cd.lenF * P.W1c[16 * H + j]
        + cd.nF * P.W1c[17 * H + j] + cd.empties * P.W1c[18 * H + j] + cd.isPass * P.W1c[19 * H + j];
      h1[j] = Math.tanh(s);
    }
    const h2 = h2s.subarray(ci * H, ci * H + H);
    for (let j = 0; j < H; j++) {
      let s = P.b2[j];
      for (let i = 0; i < H; i++) s += h1[i] * P.W2[i * H + j];
      h2[j] = Math.tanh(s);
    }
    let sc = P.b3[0];
    for (let i = 0; i < H; i++) sc += h2[i] * P.W3[i];
    scores[ci] = sc;
  }
  return { scores, h1s, h2s };
}

function backwardTurn(xs, cands, fwd, probs, chosen, adv) {
  const n = cands.length;
  const dh1Sum = new Float32Array(H);
  for (let ci = 0; ci < n; ci++) {
    const coeff = adv * (probs[ci] - (ci === chosen ? 1 : 0));
    if (coeff === 0) continue;
    const h1 = fwd.h1s.subarray(ci * H, ci * H + H);
    const h2 = fwd.h2s.subarray(ci * H, ci * H + H);
    const dh2 = new Float32Array(H);
    for (let j = 0; j < H; j++) {
      G.W3[j] += coeff * h2[j];
      dh2[j] = coeff * P.W3[j] * (1 - h2[j] * h2[j]);
      G.b2[j] += dh2[j];
    }
    G.b3[0] += coeff;
    const dh1 = new Float32Array(H);
    for (let i = 0; i < H; i++) {
      let s = 0;
      for (let j = 0; j < H; j++) { G.W2[i * H + j] += h1[i] * dh2[j]; s += P.W2[i * H + j] * dh2[j]; }
      dh1[i] = s * (1 - h1[i] * h1[i]);
      dh1Sum[i] += dh1[i];
    }
    const cd = cands[ci];
    const feats = [[cd.t, 1], [15, cd.rankF], [16, cd.lenF], [17, cd.nF], [18, cd.empties], [19, cd.isPass]];
    for (const [fi, fv] of feats) {
      if (!fv) continue;
      for (let j = 0; j < H; j++) G.W1c[fi * H + j] += fv * dh1[j];
    }
  }
  for (let i = 0; i < IN_S; i++) {
    if (!xs[i]) continue;
    for (let j = 0; j < H; j++) G.W1s[i * H + j] += xs[i] * dh1Sum[j];
  }
  for (let j = 0; j < H; j++) G.b1[j] += dh1Sum[j];
}

// ---------- Features ----------
function sharedFeatures(hand, isLandlord, nextN, prevN, last) {
  const xs = new Float32Array(IN_S);
  for (let r = 3; r <= 17; r++) xs[r - 3] = hand[r] / 4;
  xs[15] = isLandlord ? 1 : 0;
  xs[16] = handCount(hand) / 20;
  xs[17] = nextN / 20;
  xs[18] = prevN / 20;
  xs[19] = last ? 0 : 1;
  xs[20] = last ? last.rank / 17 : 0;
  xs[21] = last ? last.len / 12 : 0;
  xs[22] = last && (last.t === T.BOMB || last.t === T.ROCKET) ? 1 : 0;
  return xs;
}
function candFeature(mv, myN) {
  return {
    t: mv.t,
    rankF: mv.rank / 17,
    lenF: mv.len / 12,
    nF: mv.n / 20,
    empties: mv.n === myN && mv.n > 0 ? 1 : 0,
    isPass: mv.t === T.PASS ? 1 : 0
  };
}

// ---------- Players ----------
function policyChoose(hand, isLandlord, nextN, prevN, last, moves, mode) {
  const xs = sharedFeatures(hand, isLandlord, nextN, prevN, last);
  const myN = handCount(hand);
  const cands = moves.map(mv => candFeature(mv, myN));
  const fwd = forwardTurn(xs, cands);
  const scores = fwd.scores;
  let mx = -Infinity; for (let i = 0; i < scores.length; i++) if (scores[i] > mx) mx = scores[i];
  const probs = new Float32Array(scores.length);
  let sum = 0;
  for (let i = 0; i < scores.length; i++) { probs[i] = Math.exp(scores[i] - mx); sum += probs[i]; }
  for (let i = 0; i < probs.length; i++) probs[i] /= sum;
  let chosen;
  if (mode === 'greedy') {
    chosen = 0; for (let i = 1; i < scores.length; i++) if (scores[i] > scores[chosen]) chosen = i;
  } else if (Math.random() < 0.05) {
    chosen = (Math.random() * moves.length) | 0;
  } else {
    let r = Math.random(); chosen = probs.length - 1;
    for (let i = 0; i < probs.length; i++) { r -= probs[i]; if (r <= 0) { chosen = i; break; } }
  }
  return { chosen, xs, cands, fwd, probs };
}
function randomChoose(moves) { return (Math.random() * moves.length) | 0; }
function greedyChoose(moves, last) {
  const nonPass = moves.filter(m => m.t !== T.PASS);
  if (!last) {
    const shed = nonPass.filter(m => m.t !== T.BOMB && m.t !== T.ROCKET);
    const pool = shed.length ? shed : nonPass;
    pool.sort((a, b) => (b.n - a.n) || (a.rank - b.rank));
    return moves.indexOf(pool[0]);
  }
  const nb = nonPass.filter(m => m.t !== T.BOMB && m.t !== T.ROCKET);
  if (nb.length) { nb.sort((a, b) => a.rank - b.rank); return moves.indexOf(nb[0]); }
  const bombs = nonPass.filter(m => m.t === T.BOMB || m.t === T.ROCKET);
  if (bombs.length && Math.random() < 0.3) return moves.indexOf(bombs[0]);
  const pi = moves.findIndex(m => m.t === T.PASS);
  return pi >= 0 ? pi : 0;
}

// ---------- Game ----------
function playGame(landlord, choosers, record) {
  const { hands, bottom } = deal();
  for (const r of bottom) hands[landlord][r]++;
  let cur = landlord, last = null, lastPlayer = -1, passStreak = 0, turns = 0;
  const traj = [[], [], []];
  while (turns < 600) {
    turns++;
    const hand = hands[cur];
    const moves = genMoves(hand, last);
    const nextN = handCount(hands[(cur + 1) % 3]);
    const prevN = handCount(hands[(cur + 2) % 3]);
    const res = choosers[cur](hand, cur === landlord, nextN, prevN, last, moves);
    const mv = moves[res.chosen];
    if (record && res.xs) traj[cur].push(res);
    if (mv.t === T.PASS) {
      passStreak++;
      if (passStreak >= 2) { last = null; cur = lastPlayer; passStreak = 0; continue; }
    } else {
      for (const [r, k] of mv.use) hand[r] -= k;
      if (handCount(hand) === 0) return { winner: cur, landlord, traj, turns };
      last = mv; lastPlayer = cur; passStreak = 0;
    }
    cur = (cur + 1) % 3;
  }
  return { winner: landlord, landlord, traj, turns };
}

// ---------- Training ----------
const stats = {
  games: 0, turns: 0, startTime: Date.now(), evalHistory: [],
  baselines: { landlord: 0, farmer: 0 }, lastEval: null
};
const LR = 0.001;

function trainOneGame() {
  const landlord = stats.games % 3;
  const choosers = [0, 1, 2].map(() => (hand, isL, nN, pN, last, moves) =>
    policyChoose(hand, isL, nN, pN, last, moves, 'sample'));
  const { winner, traj, turns } = playGame(landlord, choosers, true);
  stats.turns += turns;
  for (let p = 0; p < 3; p++) {
    const isL = p === landlord;
    const reward = isL ? (winner === landlord ? 1 : -1) : (winner === landlord ? -1 : 1);
    const base = isL ? stats.baselines.landlord : stats.baselines.farmer;
    const adv = reward - base;
    if (isL) stats.baselines.landlord += 0.01 * (reward - base);
    else stats.baselines.farmer += 0.01 * (reward - base);
    for (const step of traj[p]) backwardTurn(step.xs, step.cands, step.fwd, step.probs, step.chosen, adv);
  }
  adamStep(LR);
  stats.games++;
}

function evaluate() {
  const pol = (hand, isL, nN, pN, last, moves) => policyChoose(hand, isL, nN, pN, last, moves, 'greedy');
  const rnd = (hand, isL, nN, pN, last, moves) => ({ chosen: randomChoose(moves) });
  const grd = (hand, isL, nN, pN, last, moves) => ({ chosen: greedyChoose(moves, last) });
  let lWin = 0, fWin = 0, gWin = 0; const N = 60;
  for (let i = 0; i < N; i++) {
    if (playGame(0, [pol, rnd, rnd], false).winner === 0) lWin++;
    const f = playGame(0, [rnd, pol, rnd], false);
    if (f.winner !== 0) fWin++;
    if (playGame(0, [pol, grd, grd], false).winner === 0) gWin++;
  }
  const ev = {
    games: stats.games,
    landlordVsRandom: +(lWin / N).toFixed(3),
    farmerVsRandom: +(fWin / N).toFixed(3),
    landlordVsGreedy: +(gWin / N).toFixed(3),
    elapsedSec: Math.round((Date.now() - stats.startTime) / 1000)
  };
  stats.evalHistory.push(ev);
  stats.lastEval = ev;
  return ev;
}

function saveCkpt() {
  try {
    const data = { games: stats.games, evalHistory: stats.evalHistory.slice(-100), params: {} };
    for (const k in P) data.params[k] = Array.from(P[k]);
    fs.writeFileSync(CKPT, JSON.stringify(data));
  } catch (e) { /* ignore */ }
}
function loadCkpt() {
  try {
    if (!fs.existsSync(CKPT)) return;
    const data = JSON.parse(fs.readFileSync(CKPT, 'utf8'));
    for (const k in P) if (data.params && data.params[k]) P[k].set(data.params[k]);
    stats.games = data.games || 0;
    stats.evalHistory = data.evalHistory || [];
    console.log('loaded checkpoint at games=' + stats.games);
  } catch (e) { console.log('ckpt load failed: ' + e.message); }
}
loadCkpt();

function statusJson() {
  const elapsed = (Date.now() - stats.startTime) / 1000;
  return {
    ok: true, app: 'ddz-train', games: stats.games, turns: stats.turns,
    gamesPerSec: +(stats.games / Math.max(elapsed, 0.001)).toFixed(2),
    elapsedSec: Math.round(elapsed),
    rssMB: Math.round(process.memoryUsage().rss / 1048576),
    lastEval: stats.lastEval,
    evalHistory: stats.evalHistory.slice(-30)
  };
}

if (BENCH_SECONDS > 0) {
  const t0 = Date.now();
  let lastLog = 0;
  while ((Date.now() - t0) / 1000 < BENCH_SECONDS) {
    trainOneGame();
    if (stats.games % EVAL_EVERY === 0) {
      const ev = evaluate();
      console.log(`[eval] games=${ev.games} landlordVsRandom=${ev.landlordVsRandom} farmerVsRandom=${ev.farmerVsRandom} landlordVsGreedy=${ev.landlordVsGreedy} elapsed=${ev.elapsedSec}s gps=${(stats.games / Math.max(ev.elapsedSec, 1)).toFixed(2)}`);
    }
    if (Date.now() - lastLog > 5000) {
      lastLog = Date.now();
      console.log(`[bench] games=${stats.games} elapsed=${Math.round((Date.now() - t0) / 1000)}s gps=${(stats.games / ((Date.now() - t0) / 1000)).toFixed(2)} rssMB=${Math.round(process.memoryUsage().rss / 1048576)}`);
    }
  }
  console.log('[bench] done ' + JSON.stringify(statusJson()));
  process.exit(0);
}

const server = http.createServer((req, res) => {
  const url = req.url.split('?')[0];
  res.writeHead(200, { 'Content-Type': 'application/json' });
  if (url === '/' || url === '/status') res.end(JSON.stringify(statusJson(), null, 2));
  else if (url === '/curve') res.end(JSON.stringify(stats.evalHistory, null, 2));
  else if (url === '/health') res.end(JSON.stringify({ ok: true, games: stats.games }));
  else res.end(JSON.stringify({ error: 'not found', routes: ['/', '/curve', '/health'] }));
});
server.listen(PORT, '0.0.0.0', () => console.log('ddz-train listening on port ' + PORT));

function loop() {
  const chunkStart = Date.now();
  while (Date.now() - chunkStart < 50) {
    trainOneGame();
    if (stats.games % EVAL_EVERY === 0) {
      const ev = evaluate();
      console.log(`[eval] games=${ev.games} landlordVsRandom=${ev.landlordVsRandom} farmerVsRandom=${ev.farmerVsRandom} landlordVsGreedy=${ev.landlordVsGreedy} gps=${statusJson().gamesPerSec}`);
    }
    if (stats.games % 1000 === 0) saveCkpt();
  }
  setImmediate(loop);
}
loop();
