'use strict';
// Dou Dizhu actor-critic trio v2: three seat models (landlord / farmerA / farmerB),
// each = policy MLP (move scoring) + value MLP (state value baseline).
// Fixes targeted at trio-v1 farmer weakness (passive passing, no bomb counters):
//  - partner-aware state features (partner count/threat, who played the trick,
//    opponent threat, bombs seen, unseen high cards, hand bomb strength)
//  - cooperation move features (beats partner's trick, pass lets partner win,
//    bomb vs opponent threat, leaves 1/2 cards, breaks a bomb)
//  - value baseline per step (returns-to-go - V(s)) instead of role-average baseline
//  - entropy bonus + tighter gradient clipping (anti-collapse)
// Warm start: policy weights copied from trio-v1 phase-1 models (old feature rows),
// new feature rows start near zero. Pure JS, no deps.
const http = require('http');
const fs = require('fs');
const path = require('path');
const L = require('./league.js');
const T = L.T;

const PORT = parseInt(process.env.PORT || '25921', 10);
const AC_ID = process.env.AC_ID || '1';
const CKPT = process.env.CKPT ? path.resolve(process.env.CKPT) : path.join(__dirname, `ac${AC_ID}-ckpt.json`);
const TRIO_CKPT = process.env.TRIO_CKPT ? path.resolve(process.env.TRIO_CKPT) : path.join(__dirname, `trio${AC_ID}-ckpt.json`);
const BASELINE_PATH = process.env.BASELINE ? path.resolve(process.env.BASELINE) : path.join(__dirname, 'baseline.json');
const TARGET_GAMES = parseInt(process.env.TARGET_GAMES || '200000', 10);
const EVAL_EVERY = parseInt(process.env.EVAL_EVERY || '10000', 10);
const BENCH_SECONDS = parseInt(process.env.BENCH_SECONDS || '0', 10);

const IN_S = 35, IN_C = 26, H = 64; // 23+12 state, 20+6 cand (old rows first, warm-start compatible)
const GAMMA = 0.995, ENT = 0.002, VF_COEF = 0.5;

function rnd(s) { return (Math.random() * 2 - 1) * s; }
function handCount(c) { let n = 0; for (let r = 3; r <= 17; r++) n += c[r]; return n; }

// ---------- AC model ----------
function makeAC(name) {
  const P = {};
  P.W1s = new Float32Array(IN_S * H); P.W1c = new Float32Array(IN_C * H);
  P.b1 = new Float32Array(H); P.W2 = new Float32Array(H * H); P.b2 = new Float32Array(H);
  P.W3 = new Float32Array(H); P.b3 = new Float32Array(1);
  const s1 = Math.sqrt(2 / (IN_S + IN_C + H)), s2 = Math.sqrt(2 / (2 * H));
  for (let i = 0; i < P.W1s.length; i++) P.W1s[i] = rnd(s1);
  for (let i = 0; i < P.W1c.length; i++) P.W1c[i] = rnd(s1);
  for (let i = 0; i < P.W2.length; i++) P.W2[i] = rnd(s2);
  for (let i = 0; i < P.W3.length; i++) P.W3[i] = rnd(Math.sqrt(2 / H));
  const V = {};
  V.W1 = new Float32Array(IN_S * H); V.b1 = new Float32Array(H);
  V.W2 = new Float32Array(H); V.b2 = new Float32Array(1);
  const sv = Math.sqrt(2 / (IN_S + H));
  for (let i = 0; i < V.W1.length; i++) V.W1[i] = rnd(sv);
  for (let i = 0; i < V.W2.length; i++) V.W2[i] = rnd(Math.sqrt(2 / H));
  const mk = obj => { const g = {}, m1 = {}, m2 = {}; for (const k in obj) { g[k] = new Float32Array(obj[k].length); m1[k] = new Float32Array(obj[k].length); m2[k] = new Float32Array(obj[k].length); } return { g, m1, m2 }; };
  return {
    name, P, V, optP: mk(P), optV: mk(V), adamT: 0,
    temp: 0.6, eps: 0.05, lrP: 0.0006, lrV: 0.001, gamesPlayed: 0
  };
}

function adamApply(params, opt, lr, t) {
  const b1 = 0.9, b2 = 0.999, eps = 1e-8;
  let norm = 0; for (const k in opt.g) for (let i = 0; i < opt.g[k].length; i++) norm += opt.g[k][i] * opt.g[k][i];
  norm = Math.sqrt(norm);
  const clip = norm > 1 ? 1 / norm : 1;
  for (const k in params) {
    const p = params[k], g = opt.g[k], mm = opt.m1[k], v = opt.m2[k];
    for (let i = 0; i < p.length; i++) {
      const gi = g[i] * clip;
      mm[i] = b1 * mm[i] + (1 - b1) * gi;
      v[i] = b2 * v[i] + (1 - b2) * gi * gi;
      const mh = mm[i] / (1 - Math.pow(b1, t));
      const vh = v[i] / (1 - Math.pow(b2, t));
      p[i] -= lr * mh / (Math.sqrt(vh) + eps);
    }
    g.fill(0);
  }
}

function warmStart(ac, oldParams) {
  if (!oldParams) return false;
  const P = ac.P;
  if (oldParams.W1s) for (let i = 0; i < 23 * H; i++) P.W1s[i] = oldParams.W1s[i];
  for (let i = 23 * H; i < IN_S * H; i++) P.W1s[i] = rnd(0.01);
  if (oldParams.W1c) for (let i = 0; i < 20 * H; i++) P.W1c[i] = oldParams.W1c[i];
  for (let i = 20 * H; i < IN_C * H; i++) P.W1c[i] = rnd(0.01);
  if (oldParams.b1) P.b1.set(oldParams.b1);
  if (oldParams.W2) P.W2.set(oldParams.W2);
  if (oldParams.b2) P.b2.set(oldParams.b2);
  if (oldParams.W3) P.W3.set(oldParams.W3);
  if (oldParams.b3) P.b3.set(oldParams.b3);
  return true;
}

function dumpAC(ac) {
  const dump = o => { const r = {}; for (const k in o) r[k] = Array.from(o[k]); return r; };
  return { P: dump(ac.P), V: dump(ac.V), gamesPlayed: ac.gamesPlayed, adamT: ac.adamT };
}
function loadAC(ac, d) {
  if (!d) return;
  for (const k in ac.P) if (d.P && d.P[k]) ac.P[k].set(d.P[k]);
  for (const k in ac.V) if (d.V && d.V[k]) ac.V[k].set(d.V[k]);
  ac.gamesPlayed = d.gamesPlayed || 0; ac.adamT = d.adamT || 0;
}

// ---------- Features ----------
function stateFeatures(ctx) {
  const { hand, seat, landlord, counts, last, lastPlayer, played, bombsPlayed, turns } = ctx;
  const xs = new Float32Array(IN_S);
  const isL = seat === landlord;
  const partner = isL ? -1 : (seat === (landlord + 1) % 3 ? (landlord + 2) % 3 : (landlord + 1) % 3);
  const myN = counts[seat];
  const nextN = counts[(seat + 1) % 3], prevN = counts[(seat + 2) % 3];
  // original 23 (identical to league.js sharedFeatures)
  for (let r = 3; r <= 17; r++) xs[r - 3] = hand[r] / 4;
  xs[15] = isL ? 1 : 0;
  xs[16] = myN / 20; xs[17] = nextN / 20; xs[18] = prevN / 20;
  xs[19] = last ? 0 : 1;
  xs[20] = last ? last.rank / 17 : 0;
  xs[21] = last ? last.len / 12 : 0;
  xs[22] = last && (last.t === T.BOMB || last.t === T.ROCKET) ? 1 : 0;
  // partner / threat block
  const partnerN = partner >= 0 ? counts[partner] : 0;
  const oppMin = isL ? Math.min(counts[(landlord + 1) % 3], counts[(landlord + 2) % 3]) : counts[landlord];
  xs[23] = partnerN / 20;
  xs[24] = partner >= 0 && partnerN <= 2 ? 1 : 0;
  xs[25] = oppMin / 20;
  xs[26] = oppMin <= 2 ? 1 : 0;
  xs[27] = oppMin <= 5 ? 1 : 0;
  xs[28] = last && lastPlayer === partner ? 1 : 0;
  xs[29] = last && lastPlayer >= 0 && lastPlayer !== partner && lastPlayer !== seat ? 1 : 0;
  xs[30] = ctx.prevTrickWinner === partner && partner >= 0 ? 1 : 0;
  xs[31] = Math.min(bombsPlayed, 6) / 6;
  // unseen high cards: deck total - my hand - played
  const unseen2 = 4 - hand[15] - played[15];
  const unseenJ = (1 - hand[16] - played[16]) + (1 - hand[17] - played[17]);
  xs[32] = Math.max(0, unseen2 + unseenJ) / 6;
  let myBombs = 0; for (let r = 3; r <= 15; r++) if (hand[r] === 4) myBombs++;
  if (hand[16] && hand[17]) myBombs++;
  xs[33] = Math.min(myBombs, 3) / 3;
  xs[34] = Math.min(turns, 60) / 60;
  return { xs, isL, partner, partnerN, oppMin };
}

function candFeatures(mv, ctx, sf) {
  const myN = ctx.counts[ctx.seat];
  const isPass = mv.t === T.PASS;
  const isBomb = mv.t === T.BOMB || mv.t === T.ROCKET;
  let breaksBomb = 0;
  if (!isPass && !isBomb) for (const [r] of mv.use) if (ctx.hand[r] === 4) { breaksBomb = 1; break; }
  const feats = [[mv.t, 1], [15, mv.rank / 17], [16, mv.len / 12], [17, mv.n / 20],
    [18, mv.n === myN && mv.n > 0 ? 1 : 0], [19, isPass ? 1 : 0],
    [20, !isPass && sf.xs[28] ? 1 : 0],                                  // beats partner's trick
    [21, isPass && sf.xs[28] && sf.partnerN <= 5 ? 1 : 0],               // pass lets partner keep trick near end
    [22, isBomb && sf.oppMin <= 3 ? 1 : 0],                              // bomb vs opponent threat
    [23, !isPass && myN - mv.n === 1 ? 1 : 0],                           // leaves 1 card
    [24, !isPass && myN - mv.n === 2 ? 1 : 0],                           // leaves 2 cards
    [25, breaksBomb]];
  return feats;
}

// ---------- Forward / backward ----------
function forwardPolicy(ac, xs, candsFeats) {
  const P = ac.P, n = candsFeats.length;
  const pre = new Float32Array(H);
  for (let j = 0; j < H; j++) {
    let s = P.b1[j];
    for (let i = 0; i < IN_S; i++) if (xs[i]) s += xs[i] * P.W1s[i * H + j];
    pre[j] = s;
  }
  const h1s = new Float32Array(n * H), h2s = new Float32Array(n * H), scores = new Float32Array(n);
  for (let ci = 0; ci < n; ci++) {
    const h1 = h1s.subarray(ci * H, ci * H + H);
    for (let j = 0; j < H; j++) {
      let s = pre[j];
      for (const [fi, fv] of candsFeats[ci]) if (fv) s += fv * P.W1c[fi * H + j];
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

function forwardValue(ac, xs) {
  const V = ac.V;
  const h = new Float32Array(H);
  for (let j = 0; j < H; j++) {
    let s = V.b1[j];
    for (let i = 0; i < IN_S; i++) if (xs[i]) s += xs[i] * V.W1[i * H + j];
    h[j] = Math.tanh(s);
  }
  let out = V.b2[0];
  for (let i = 0; i < H; i++) out += h[i] * V.W2[i];
  return { v: Math.tanh(out), h };
}

function backwardStep(ac, step, adv, target) {
  const P = ac.P, G = ac.optP.g;
  const { xs, candsFeats, fwd, probs, chosen } = step;
  const n = candsFeats.length;
  let ent = 0; for (let i = 0; i < n; i++) if (probs[i] > 0) ent -= probs[i] * Math.log(probs[i]);
  const dh1Sum = new Float32Array(H);
  for (let ci = 0; ci < n; ci++) {
    const p = probs[ci];
    const coeff = adv * (p - (ci === chosen ? 1 : 0)) + (p > 0 ? ENT * p * (Math.log(p) + ent) : 0);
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
    for (const [fi, fv] of candsFeats[ci]) {
      if (!fv) continue;
      for (let j = 0; j < H; j++) G.W1c[fi * H + j] += fv * dh1[j];
    }
  }
  for (let i = 0; i < IN_S; i++) {
    if (!xs[i]) continue;
    for (let j = 0; j < H; j++) G.W1s[i * H + j] += xs[i] * dh1Sum[j];
  }
  for (let j = 0; j < H; j++) G.b1[j] += dh1Sum[j];
  // value gradient: loss = VF_COEF * 0.5 * (v - target)^2, v = tanh(out)
  const VG = ac.optV.g;
  const dv = VF_COEF * (step.v - target) * (1 - step.v * step.v);
  VG.b2[0] += dv;
  for (let i = 0; i < H; i++) {
    VG.W2[i] += dv * step.vh[i];
    const dh = dv * ac.V.W2[i] * (1 - step.vh[i] * step.vh[i]);
    VG.b1[i] += dh;
    for (let s = 0; s < IN_S; s++) if (xs[s]) VG.W1[s * H + i] += xs[s] * dh;
  }
}

// ---------- Game ----------
function acChoose(ac, ctx, moves, mode) {
  const sf = stateFeatures(ctx);
  const candsFeats = moves.map(mv => candFeatures(mv, ctx, sf));
  const fwd = forwardPolicy(ac, sf.xs, candsFeats);
  const scores = fwd.scores;
  const temp = mode === 'greedy' ? 1 : ac.temp;
  let mx = -Infinity; for (let i = 0; i < scores.length; i++) if (scores[i] > mx) mx = scores[i];
  const probs = new Float32Array(scores.length);
  let sum = 0;
  for (let i = 0; i < scores.length; i++) { probs[i] = Math.exp((scores[i] - mx) / temp); sum += probs[i]; }
  for (let i = 0; i < probs.length; i++) probs[i] /= sum;
  let chosen;
  if (mode === 'greedy') {
    chosen = 0; for (let i = 1; i < scores.length; i++) if (scores[i] > scores[chosen]) chosen = i;
  } else if (Math.random() < ac.eps) {
    chosen = (Math.random() * moves.length) | 0;
  } else {
    let r = Math.random(); chosen = probs.length - 1;
    for (let i = 0; i < probs.length; i++) { r -= probs[i]; if (r <= 0) { chosen = i; break; } }
  }
  const vf = forwardValue(ac, sf.xs);
  return { chosen, step: { xs: sf.xs, candsFeats, fwd, probs, chosen, v: vf.v, vh: vf.h } };
}

// choosers[seat] = (ctx, moves) => {chosen, step?}
function playGame(landlord, choosers, record) {
  const { hands, bottom } = L.deal();
  for (const r of bottom) hands[landlord][r]++;
  const played = new Int8Array(18);
  let bombsPlayed = 0, prevTrickWinner = -1;
  let cur = landlord, last = null, lastPlayer = -1, passStreak = 0, turns = 0;
  const traj = [[], [], []];
  const moveLog = [];
  while (turns < 600) {
    turns++;
    const hand = hands[cur];
    const moves = L.genMoves(hand, last);
    const counts = [handCount(hands[0]), handCount(hands[1]), handCount(hands[2])];
    const ctx = { hand, seat: cur, landlord, counts, last, lastPlayer, played, bombsPlayed, turns, prevTrickWinner };
    const res = choosers[cur](ctx, moves);
    const mv = moves[res.chosen];
    if (record && res.step) traj[cur].push(res.step);
    moveLog.push({ seat: cur, t: mv.t, lastT: last ? last.t : -1, lastPlayer });
    if (mv.t === T.PASS) {
      passStreak++;
      if (passStreak >= 2) { prevTrickWinner = lastPlayer; last = null; cur = lastPlayer; passStreak = 0; continue; }
    } else {
      for (const [r, k] of mv.use) { hand[r] -= k; played[r] += k; }
      if (mv.t === T.BOMB || mv.t === T.ROCKET) bombsPlayed++;
      if (handCount(hand) === 0) return { winner: cur, landlord, traj, turns, moveLog };
      last = mv; lastPlayer = cur; passStreak = 0;
    }
    cur = (cur + 1) % 3;
  }
  return { winner: landlord, landlord, traj, turns, moveLog };
}

// ---------- Setup ----------
const models = { landlord: makeAC('landlord'), farmerA: makeAC('farmerA'), farmerB: makeAC('farmerB') };
const seatModels = [models.landlord, models.farmerA, models.farmerB];
let oldTrio = null;   // league-format frozen trio-v1 models {landlord, farmerA, farmerB}
let baseline = null;
const stats = { games: 0, turns: 0, startTime: Date.now(), evalHistory: [], weaknessReports: [], done: false, warmStarted: false };

function loadOld() {
  try {
    const data = JSON.parse(fs.readFileSync(TRIO_CKPT, 'utf8'));
    oldTrio = {};
    for (const name of ['landlord', 'farmerA', 'farmerB']) {
      const m = L.makeModel('old-' + name, { temp: 1, eps: 0, lr: 0, frozen: true });
      L.loadParams(m, data.models[name].params);
      oldTrio[name] = m;
      if (warmStart(models[name], data.models[name].params)) stats.warmStarted = true;
    }
    console.log('old trio loaded + warm start done (trio games=' + data.games + ')');
  } catch (e) { console.log('old trio load failed: ' + e.message); }
  try {
    const data = JSON.parse(fs.readFileSync(BASELINE_PATH, 'utf8'));
    baseline = L.makeModel('baseline', { temp: 1, eps: 0, lr: 0, frozen: true });
    L.loadParams(baseline, data.params || data);
    console.log('baseline loaded');
  } catch (e) { console.log('baseline load failed: ' + e.message); }
}

function saveCkpt() {
  try {
    const data = { games: stats.games, turns: stats.turns, evalHistory: stats.evalHistory.slice(-100), weaknessReports: stats.weaknessReports.slice(-20), models: {} };
    for (const name of Object.keys(models)) data.models[name] = dumpAC(models[name]);
    fs.writeFileSync(CKPT, JSON.stringify(data));
  } catch (e) { /* ignore */ }
}
function loadCkpt() {
  try {
    if (!fs.existsSync(CKPT)) return false;
    const data = JSON.parse(fs.readFileSync(CKPT, 'utf8'));
    stats.games = data.games || 0; stats.turns = data.turns || 0;
    stats.evalHistory = data.evalHistory || []; stats.weaknessReports = data.weaknessReports || [];
    for (const name of Object.keys(models)) loadAC(models[name], data.models && data.models[name]);
    console.log('ac checkpoint loaded: games=' + stats.games);
    return true;
  } catch (e) { console.log('ac ckpt load failed: ' + e.message); return false; }
}

// ---------- Training ----------
function trainOneGame() {
  const choosers = seatModels.map(ac => (ctx, moves) => acChoose(ac, ctx, moves, 'sample'));
  const res = playGame(0, choosers, true);
  const landlordWon = res.winner === 0;
  for (let seat = 0; seat < 3; seat++) {
    const ac = seatModels[seat];
    const reward = seat === 0 ? (landlordWon ? 1 : -1) : (landlordWon ? -1 : 1);
    const steps = res.traj[seat];
    let G = reward;
    for (let t = steps.length - 1; t >= 0; t--) {
      const adv = G - steps[t].v;
      backwardStep(ac, steps[t], adv, G);
      G *= GAMMA;
    }
    ac.adamT++;
    adamApply(ac.P, ac.optP, ac.lrP, ac.adamT);
    adamApply(ac.V, ac.optV, ac.lrV, ac.adamT);
    ac.gamesPlayed++;
  }
  stats.games++; stats.turns += res.turns;
}

// ---------- Eval ----------
function oldChooser(m) {
  return (ctx, moves) => {
    const res = L.policyChoose(m, ctx.hand, ctx.seat === ctx.landlord,
      ctx.counts[(ctx.seat + 1) % 3], ctx.counts[(ctx.seat + 2) % 3], ctx.last, moves, 'greedy');
    return { chosen: res.chosen };
  };
}
function newChooser(ac) { return (ctx, moves) => acChoose(ac, ctx, moves, 'greedy'); }

function evalMatch(landlordChooser, farmerChoosers, games) {
  let landlordWins = 0;
  const choosers = [landlordChooser, farmerChoosers[0], farmerChoosers[1]];
  for (let g = 0; g < games; g++) {
    const res = playGame(0, choosers, false);
    if (res.winner === 0) landlordWins++;
  }
  return landlordWins / games;
}

function weaknessStats(landlordChooser, farmerChoosers, games) {
  // farmer behavior stats vs a fixed landlord
  let farmerWins = 0, turns = 0;
  const F = { decisions: 0, pass: 0, passVsBomb: 0, bombOpp: 0, bomb: 0, plane: 0, straight: 0 };
  const choosers = [landlordChooser, farmerChoosers[0], farmerChoosers[1]];
  for (let g = 0; g < games; g++) {
    const res = playGame(0, choosers, false);
    if (res.winner !== 0) farmerWins++;
    turns += res.turns;
    for (const e of res.moveLog) {
      if (e.seat === 0) continue;
      F.decisions++;
      if (e.t === T.PASS) { F.pass++; if (e.lastT === T.BOMB || e.lastT === T.ROCKET) F.passVsBomb++; }
      if (e.lastT === T.BOMB || e.lastT === T.ROCKET) F.bombOpp++;
      if (e.t === T.BOMB || e.t === T.ROCKET) F.bomb++;
      if (e.t === T.PLANE || e.t === T.PLANE1 || e.t === T.PLANE2) F.plane++;
      if (e.t === T.STRAIGHT) F.straight++;
    }
  }
  const d = Math.max(F.decisions, 1);
  return {
    farmerWinRate: +(farmerWins / games).toFixed(3), avgTurns: +(turns / games).toFixed(1),
    passRate: +(F.pass / d).toFixed(3),
    passVsBomb: F.bombOpp ? +(F.passVsBomb / F.bombOpp).toFixed(3) : 0,
    bombRate: +(F.bomb / d).toFixed(3), planeRate: +(F.plane / d).toFixed(3), straightRate: +(F.straight / d).toFixed(3)
  };
}

function runEval() {
  const G = 200;
  const ev = { games: stats.games };
  ev.selfLandlordWinRate = +evalMatch(newChooser(models.landlord), [newChooser(models.farmerA), newChooser(models.farmerB)], G).toFixed(3);
  if (oldTrio) {
    ev.newLandlordVsOldFarmers = +evalMatch(newChooser(models.landlord), [oldChooser(oldTrio.farmerA), oldChooser(oldTrio.farmerB)], G).toFixed(3);
    ev.oldLandlordVsNewFarmers = +evalMatch(oldChooser(oldTrio.landlord), [newChooser(models.farmerA), newChooser(models.farmerB)], G).toFixed(3);
    ev.oldLandlordVsOldFarmers = +evalMatch(oldChooser(oldTrio.landlord), [oldChooser(oldTrio.farmerA), oldChooser(oldTrio.farmerB)], G).toFixed(3);
  }
  if (baseline) {
    ev.newLandlordVsBaselineFarmers = +evalMatch(newChooser(models.landlord), [oldChooser(baseline), oldChooser(baseline)], G).toFixed(3);
    ev.baselineLandlordVsNewFarmers = +evalMatch(oldChooser(baseline), [newChooser(models.farmerA), newChooser(models.farmerB)], G).toFixed(3);
  }
  stats.evalHistory.push(ev);
  console.log('[eval] ' + JSON.stringify(ev));
  if (oldTrio && stats.games % (EVAL_EVERY * 5) === 0) {
    const w = {
      games: stats.games,
      newFarmersVsOldLandlord: weaknessStats(oldChooser(oldTrio.landlord), [newChooser(models.farmerA), newChooser(models.farmerB)], 150),
      oldFarmersVsOldLandlord: weaknessStats(oldChooser(oldTrio.landlord), [oldChooser(oldTrio.farmerA), oldChooser(oldTrio.farmerB)], 150)
    };
    stats.weaknessReports.push(w);
    console.log('[weakness] ' + JSON.stringify(w));
  }
  return ev;
}

// ---------- Main ----------
function statusJson() {
  const elapsed = (Date.now() - stats.startTime) / 1000;
  return {
    acId: AC_ID, games: stats.games, targetGames: TARGET_GAMES, done: stats.done, warmStarted: stats.warmStarted,
    gamesPerSec: +(stats.games / Math.max(elapsed, 1)).toFixed(2), elapsedSec: Math.round(elapsed),
    lastEval: stats.evalHistory.length ? stats.evalHistory[stats.evalHistory.length - 1] : null,
    lastWeakness: stats.weaknessReports.length ? stats.weaknessReports[stats.weaknessReports.length - 1] : null
  };
}

loadOld();
const resumed = loadCkpt();
if (!resumed) { runEval(); saveCkpt(); }

const server = http.createServer((req, res) => {
  res.setHeader('Content-Type', 'application/json');
  const url = req.url.split('?')[0];
  if (url === '/' || url === '/status') res.end(JSON.stringify(statusJson(), null, 2));
  else if (url === '/curve') res.end(JSON.stringify(stats.evalHistory, null, 2));
  else if (url === '/weakness') res.end(JSON.stringify(stats.weaknessReports, null, 2));
  else if (url === '/health') res.end(JSON.stringify({ ok: true, games: stats.games, done: stats.done }));
  else res.end(JSON.stringify({ error: 'not found', routes: ['/', '/curve', '/weakness', '/health'] }));
});
server.listen(PORT, () => console.log('ac' + AC_ID + ' listening on ' + PORT));

function loop() {
  const t0 = Date.now();
  while (Date.now() - t0 < 40) {
    if (stats.games >= TARGET_GAMES) {
      if (!stats.done) { stats.done = true; runEval(); saveCkpt(); console.log('[done] ' + JSON.stringify(statusJson())); }
      break;
    }
    trainOneGame();
    if (stats.games % EVAL_EVERY === 0) runEval();
    if (stats.games % 1000 === 0) saveCkpt();
  }
  if (BENCH_SECONDS && (Date.now() - stats.startTime) / 1000 >= BENCH_SECONDS) {
    console.log('[bench] done ' + JSON.stringify(statusJson()));
    process.exit(0);
  }
  setImmediate(loop);
}
loop();
