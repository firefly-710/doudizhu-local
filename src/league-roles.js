'use strict';
// Dou Dizhu league training, ROLE-SPLIT variant: each archetype (explorer /
// greedy / exploiter) owns TWO networks - a landlord net and a farmer net
// (the two farmer seats share the farmer net). The frozen baseline stays a
// single shared network so evals remain comparable with league.js runs.
// Warm start: a v1 checkpoint from league.js (one shared net per archetype)
// is copied into both role nets; v2 checkpoints store both nets separately.
// Pure JS, no deps. Policy: MLP scoring each legal move, REINFORCE + Adam.
const http = require('http');
const fs = require('fs');
const path = require('path');

const PORT = parseInt(process.env.PORT || '25901', 10);
const LEAGUE_ID = process.env.LEAGUE_ID || '1';
const BASELINE_PATH = process.env.BASELINE ? path.resolve(process.env.BASELINE) : path.join(__dirname, 'baseline.json');
const CKPT = process.env.CKPT ? path.resolve(process.env.CKPT) : path.join(__dirname, `league${LEAGUE_ID}-ckpt.json`);
const EVAL_EVERY = parseInt(process.env.EVAL_EVERY || '1000', 10);
const MATRIX_EVERY = parseInt(process.env.MATRIX_EVERY || '5000', 10);
const BENCH_SECONDS = parseInt(process.env.BENCH_SECONDS || '0', 10);

// ---------- Cards & moves ----------
const T = { PASS:0, SINGLE:1, PAIR:2, TRIPLE:3, TRIPLE1:4, TRIPLE2:5, STRAIGHT:6, PAIRST:7, PLANE:8, PLANE1:9, PLANE2:10, FOUR2:11, FOUR22:12, BOMB:13, ROCKET:14 };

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
  for (const r of triples) {
    const ss = singles.filter(s => s !== r);
    const sPick = [...new Set([...ss.slice(0, 4), ...ss.filter(s => s >= 16)])];
    for (const s of sPick) add([[r, 3], [s, 1]], T.TRIPLE1, r);
    const pp = pairs.filter(p => p !== r).slice(0, 4);
    for (const p of pp) add([[r, 3], [p, 2]], T.TRIPLE2, r);
  }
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
  for (let s = 3; s <= 10; s++) {
    if (!c[s]) continue;
    for (let e = s; e <= 14 && c[e] >= 1; e++) {
      const len = e - s + 1;
      if (len >= 5) { const use = []; for (let r = s; r <= e; r++) use.push([r, 1]); add(use, T.STRAIGHT, e, len); }
    }
  }
  for (let s = 3; s <= 12; s++) {
    if (c[s] < 2) continue;
    for (let e = s; e <= 14 && c[e] >= 2; e++) {
      const len = e - s + 1;
      if (len >= 3) { const use = []; for (let r = s; r <= e; r++) use.push([r, 2]); add(use, T.PAIRST, e, len); }
    }
  }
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

// ---------- Model ----------
const IN_S = 23, IN_C = 20, H = 64;
function rnd(scale) { return (Math.random() * 2 - 1) * scale; }

function makeModel(name, cfg) {
  const P = {};
  P.W1s = new Float32Array(IN_S * H); P.W1c = new Float32Array(IN_C * H);
  P.b1 = new Float32Array(H); P.W2 = new Float32Array(H * H); P.b2 = new Float32Array(H);
  P.W3 = new Float32Array(H); P.b3 = new Float32Array(1);
  const s1 = Math.sqrt(2 / (IN_S + IN_C + H)), s2 = Math.sqrt(2 / (2 * H));
  for (let i = 0; i < P.W1s.length; i++) P.W1s[i] = rnd(s1);
  for (let i = 0; i < P.W1c.length; i++) P.W1c[i] = rnd(s1);
  for (let i = 0; i < P.W2.length; i++) P.W2[i] = rnd(s2);
  for (let i = 0; i < P.W3.length; i++) P.W3[i] = rnd(Math.sqrt(2 / H));
  const G = {}, M1 = {}, M2 = {};
  for (const k in P) { G[k] = new Float32Array(P[k].length); M1[k] = new Float32Array(P[k].length); M2[k] = new Float32Array(P[k].length); }
  return {
    name, P, G, M1, M2, adamT: 0,
    temp: cfg.temp, eps: cfg.eps, lr: cfg.lr,
    frozen: !!cfg.frozen,
    baselines: { landlord: 0, farmer: 0 },
    gamesPlayed: 0, evalHistory: []
  };
}

function loadParams(model, params) {
  for (const k in model.P) if (params && params[k]) model.P[k].set(params[k]);
}
function dumpParams(model) {
  const out = {};
  for (const k in model.P) out[k] = Array.from(model.P[k]);
  return out;
}

function adamStep(m) {
  m.adamT++;
  const b1 = 0.9, b2 = 0.999, eps = 1e-8, lr = m.lr;
  let norm = 0; for (const k in m.G) for (let i = 0; i < m.G[k].length; i++) norm += m.G[k][i] * m.G[k][i];
  norm = Math.sqrt(norm);
  const clip = norm > 5 ? 5 / norm : 1;
  for (const k in m.P) {
    const p = m.P[k], g = m.G[k], mm = m.M1[k], v = m.M2[k];
    for (let i = 0; i < p.length; i++) {
      const gi = g[i] * clip;
      mm[i] = b1 * mm[i] + (1 - b1) * gi;
      v[i] = b2 * v[i] + (1 - b2) * gi * gi;
      const mh = mm[i] / (1 - Math.pow(b1, m.adamT));
      const vh = v[i] / (1 - Math.pow(b2, m.adamT));
      p[i] -= lr * mh / (Math.sqrt(vh) + eps);
    }
    g.fill(0);
  }
}

function forwardTurn(m, xs, cands) {
  const P = m.P, n = cands.length;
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

function backwardTurn(m, xs, cands, fwd, probs, chosen, adv) {
  const P = m.P, G = m.G, n = cands.length;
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
    t: mv.t, rankF: mv.rank / 17, lenF: mv.len / 12, nF: mv.n / 20,
    empties: mv.n === myN && mv.n > 0 ? 1 : 0, isPass: mv.t === T.PASS ? 1 : 0
  };
}

// mode: 'sample' uses model temp/eps; 'greedy' is argmax (eval / baseline seats)
function policyChoose(m, hand, isLandlord, nextN, prevN, last, moves, mode) {
  const xs = sharedFeatures(hand, isLandlord, nextN, prevN, last);
  const myN = handCount(hand);
  const cands = moves.map(mv => candFeature(mv, myN));
  const fwd = forwardTurn(m, xs, cands);
  const scores = fwd.scores;
  const temp = mode === 'greedy' ? 1 : m.temp;
  let mx = -Infinity; for (let i = 0; i < scores.length; i++) if (scores[i] > mx) mx = scores[i];
  const probs = new Float32Array(scores.length);
  let sum = 0;
  for (let i = 0; i < scores.length; i++) { probs[i] = Math.exp((scores[i] - mx) / temp); sum += probs[i]; }
  for (let i = 0; i < probs.length; i++) probs[i] /= sum;
  let chosen;
  if (mode === 'greedy') {
    chosen = 0; for (let i = 1; i < scores.length; i++) if (scores[i] > scores[chosen]) chosen = i;
  } else if (Math.random() < m.eps) {
    chosen = (Math.random() * moves.length) | 0;
  } else {
    let r = Math.random(); chosen = probs.length - 1;
    for (let i = 0; i < probs.length; i++) { r -= probs[i]; if (r <= 0) { chosen = i; break; } }
  }
  return { chosen, xs, cands, fwd, probs, model: m };
}

function randomChoose(moves) { return (Math.random() * moves.length) | 0; }
function greedyHeuristicChoose(moves, last) {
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
// choosers[seat] = (hand, isL, nN, pN, last, moves) => {chosen, ...}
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

// ---------- League ----------
const ARCHETYPES = {
  explorer: { temp: 1.6, eps: 0.15, lr: 0.0012, weight: 0.30 },
  greedy:   { temp: 0.35, eps: 0.02, lr: 0.0008, weight: 0.25 },
  exploiter:{ temp: 0.8, eps: 0.05, lr: 0.0010, weight: 0.30 }
};
const BASELINE_WEIGHT = 0.15;

const stats = { games: 0, turns: 0, startTime: Date.now(), matrixHistory: [], lastMatrix: null };
let models = {};
let baseline = null;

function initLeague() {
  models = {};
  for (const name of Object.keys(ARCHETYPES)) {
    models[name] = {
      landlord: makeModel(name + '-L', ARCHETYPES[name]),
      farmer: makeModel(name + '-F', ARCHETYPES[name]),
      evalHistory: []
    };
  }
  baseline = makeModel('baseline', { temp: 1, eps: 0, lr: 0, frozen: true });
  try {
    const data = JSON.parse(fs.readFileSync(BASELINE_PATH, 'utf8'));
    loadParams(baseline, data.params || data);
    baseline.sourceGames = data.games || null;
    console.log('baseline loaded from ' + BASELINE_PATH + ' (source games=' + baseline.sourceGames + ')');
  } catch (e) {
    console.log('baseline load failed, using random frozen baseline: ' + e.message);
  }
  loadCkpt();
}

function pickSeatName() {
  const entries = Object.entries(ARCHETYPES).map(([n, c]) => [n, c.weight]);
  entries.push(['baseline', BASELINE_WEIGHT]);
  let r = Math.random();
  for (const [n, w] of entries) { r -= w; if (r <= 0) return n; }
  return 'exploiter';
}

// A "player" pairs a landlord net with a farmer net; baseline uses one shared net.
function playerOf(name) {
  if (name === 'baseline') return { landlord: baseline, farmer: baseline };
  return models[name];
}
function seatModel(name, isLandlord) {
  const p = playerOf(name);
  return isLandlord ? p.landlord : p.farmer;
}

function trainOneGame() {
  const landlord = stats.games % 3;
  let seatNames;
  do { seatNames = [pickSeatName(), pickSeatName(), pickSeatName()]; }
  while (seatNames.every(n => n === 'baseline'));
  const seats = seatNames.map((n, p) => seatModel(n, p === landlord));
  const choosers = seats.map(m => (hand, isL, nN, pN, last, moves) =>
    policyChoose(m, hand, isL, nN, pN, last, moves, m.frozen ? 'greedy' : 'sample'));
  const { winner, traj, turns } = playGame(landlord, choosers, true);
  stats.turns += turns;
  const touched = new Set();
  for (let p = 0; p < 3; p++) {
    const m = seats[p];
    if (m.frozen) continue;
    m.gamesPlayed++;
    const isL = p === landlord;
    const reward = isL ? (winner === landlord ? 1 : -1) : (winner === landlord ? -1 : 1);
    const base = isL ? m.baselines.landlord : m.baselines.farmer;
    const adv = reward - base;
    if (isL) m.baselines.landlord += 0.01 * (reward - base);
    else m.baselines.farmer += 0.01 * (reward - base);
    for (const step of traj[p]) backwardTurn(m, step.xs, step.cands, step.fwd, step.probs, step.chosen, adv);
    touched.add(m);
  }
  for (const m of touched) adamStep(m);
  stats.games++;
}

// A (landlord) vs B (farmers): returns landlord win rate over N games; both play greedy.
// A and B are players ({landlord, farmer} nets); each seat uses its role net.
function duelLandlord(A, B, N) {
  const ca = (hand, isL, nN, pN, last, moves) => policyChoose(A.landlord, hand, isL, nN, pN, last, moves, 'greedy');
  const cb = (hand, isL, nN, pN, last, moves) => policyChoose(B.farmer, hand, isL, nN, pN, last, moves, 'greedy');
  let wins = 0;
  for (let i = 0; i < N; i++) if (playGame(0, [ca, cb, cb], false).winner === 0) wins++;
  return wins / N;
}

function evaluateModel(name) {
  const N = 60;
  const P = playerOf(name), BP = playerOf('baseline');
  const vsBaseLandlord = duelLandlord(P, BP, N);
  const baseLandlordWin = duelLandlord(BP, P, N);
  const heur = (hand, isL, nN, pN, last, moves) => ({ chosen: greedyHeuristicChoose(moves, last) });
  const pol = (hand, isL, nN, pN, last, moves) => policyChoose(P.landlord, hand, isL, nN, pN, last, moves, 'greedy');
  let gWin = 0;
  for (let i = 0; i < N; i++) if (playGame(0, [pol, heur, heur], false).winner === 0) gWin++;
  const ev = {
    games: stats.games,
    vsBaselineLandlord: +vsBaseLandlord.toFixed(3),
    vsBaselineFarmer: +(1 - baseLandlordWin).toFixed(3),
    vsHeuristicLandlord: +(gWin / N).toFixed(3),
    landlordGames: P.landlord.gamesPlayed,
    farmerGames: P.farmer.gamesPlayed,
    elapsedSec: Math.round((Date.now() - stats.startTime) / 1000)
  };
  models[name].evalHistory.push(ev);
  return ev;
}

function evaluateMatrix() {
  const names = [...Object.keys(models), 'baseline'];
  const matrix = {};
  for (const a of names) {
    matrix[a] = {};
    for (const b of names) {
      if (a === b) { matrix[a][b] = null; continue; }
      // A score vs B: avg of (A landlord win rate, A farmer win rate)
      const l = duelLandlord(playerOf(a), playerOf(b), 40);
      const f = 1 - duelLandlord(playerOf(b), playerOf(a), 40);
      matrix[a][b] = +((l + f) / 2).toFixed(3);
    }
  }
  const entry = { games: stats.games, matrix, elapsedSec: Math.round((Date.now() - stats.startTime) / 1000) };
  stats.matrixHistory.push(entry);
  stats.lastMatrix = entry;
  return entry;
}

function dumpRole(m) {
  return { params: dumpParams(m), baselines: m.baselines, gamesPlayed: m.gamesPlayed, adamT: m.adamT };
}
function loadRole(m, saved) {
  if (!saved) return;
  loadParams(m, saved.params);
  m.baselines = saved.baselines || { landlord: 0, farmer: 0 };
  m.gamesPlayed = saved.gamesPlayed || 0;
  m.adamT = saved.adamT || 0;
}

function saveCkpt() {
  try {
    const data = { version: 2, games: stats.games, turns: stats.turns, models: {}, matrixHistory: stats.matrixHistory.slice(-50) };
    for (const name of Object.keys(models)) {
      const p = models[name];
      data.models[name] = {
        landlord: dumpRole(p.landlord),
        farmer: dumpRole(p.farmer),
        evalHistory: p.evalHistory.slice(-100)
      };
    }
    fs.writeFileSync(CKPT, JSON.stringify(data));
  } catch (e) { /* ignore */ }
}
function loadCkpt() {
  try {
    if (!fs.existsSync(CKPT)) return;
    const data = JSON.parse(fs.readFileSync(CKPT, 'utf8'));
    stats.games = data.games || 0;
    stats.turns = data.turns || 0;
    stats.matrixHistory = data.matrixHistory || [];
    for (const name of Object.keys(models)) {
      const saved = data.models && data.models[name];
      if (!saved) continue;
      if (saved.landlord && saved.farmer) {
        // v2: separate role nets
        loadRole(models[name].landlord, saved.landlord);
        loadRole(models[name].farmer, saved.farmer);
      } else if (saved.params) {
        // v1 warm start: copy the shared net into both role nets
        loadRole(models[name].landlord, saved);
        loadRole(models[name].farmer, saved);
        console.log('warm-started ' + name + ' role nets from v1 shared checkpoint');
      }
      models[name].evalHistory = saved.evalHistory || [];
    }
    console.log('league checkpoint loaded at games=' + stats.games);
  } catch (e) { console.log('league ckpt load failed: ' + e.message); }
}

function statusJson() {
  const elapsed = (Date.now() - stats.startTime) / 1000;
  const out = {
    ok: true, app: 'ddz-league-roles', leagueId: LEAGUE_ID,
    games: stats.games, turns: stats.turns,
    gamesPerSec: +(stats.games / Math.max(elapsed, 0.001)).toFixed(2),
    elapsedSec: Math.round(elapsed),
    rssMB: Math.round(process.memoryUsage().rss / 1048576),
    baselineSourceGames: baseline ? baseline.sourceGames : null,
    models: {}, lastMatrix: stats.lastMatrix
  };
  for (const name of Object.keys(models)) {
    const p = models[name];
    out.models[name] = {
      temp: p.landlord.temp, eps: p.landlord.eps, lr: p.landlord.lr,
      landlordGames: p.landlord.gamesPlayed, farmerGames: p.farmer.gamesPlayed,
      lastEval: p.evalHistory[p.evalHistory.length - 1] || null
    };
  }
  return out;
}

function runEvalCycle() {
  for (const name of Object.keys(models)) {
    const ev = evaluateModel(name);
    console.log(`[eval:${name}] games=${ev.games} vsBaseL=${ev.vsBaselineLandlord} vsBaseF=${ev.vsBaselineFarmer} vsHeurL=${ev.vsHeuristicLandlord} gps=${statusJson().gamesPerSec}`);
  }
}

function main() {
  initLeague();
  if (BENCH_SECONDS > 0) {
    const t0 = Date.now();
    while ((Date.now() - t0) / 1000 < BENCH_SECONDS) {
      trainOneGame();
      if (stats.games % EVAL_EVERY === 0) runEvalCycle();
      if (stats.games % MATRIX_EVERY === 0) { const mx = evaluateMatrix(); console.log('[matrix] ' + JSON.stringify(mx.matrix)); }
    }
    console.log('[bench] done ' + JSON.stringify(statusJson()));
    process.exit(0);
  }
  const server = http.createServer((req, res) => {
    const url = req.url.split('?')[0];
    res.writeHead(200, { 'Content-Type': 'application/json' });
    if (url === '/' || url === '/status') res.end(JSON.stringify(statusJson(), null, 2));
    else if (url === '/curve') {
      const out = {};
      for (const name of Object.keys(models)) out[name] = models[name].evalHistory;
      res.end(JSON.stringify(out, null, 2));
    } else if (url === '/matrix') res.end(JSON.stringify(stats.matrixHistory, null, 2));
    else if (url === '/health') res.end(JSON.stringify({ ok: true, games: stats.games }));
    else res.end(JSON.stringify({ error: 'not found', routes: ['/', '/curve', '/matrix', '/health'] }));
  });
  server.listen(PORT, '0.0.0.0', () => console.log(`ddz-league ${LEAGUE_ID} listening on port ${PORT}`));
  function loop() {
    const chunkStart = Date.now();
    while (Date.now() - chunkStart < 50) {
      trainOneGame();
      if (stats.games % EVAL_EVERY === 0) runEvalCycle();
      if (stats.games % MATRIX_EVERY === 0) { const mx = evaluateMatrix(); console.log('[matrix] games=' + mx.games + ' ' + JSON.stringify(mx.matrix)); }
      if (stats.games % 1000 === 0) saveCkpt();
    }
    setImmediate(loop);
  }
  loop();
}

if (require.main === module) main();

module.exports = { T, genMoves, deal, playGame, makeModel, loadParams, dumpParams, policyChoose, greedyHeuristicChoose, duelLandlord };
