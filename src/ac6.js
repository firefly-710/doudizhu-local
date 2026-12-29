'use strict';
// Dou Dizhu actor-critic trio v4: capacity expansion.
//  - full card-counting state features: played counts and unseen counts per rank
//    (unseen = opponents' combined hands), unseen-bomb/rocket inference,
//    last-play type one-hot (IN_S 35 -> 84)
//  - richer move features: post-move bombs/singles structure, control-card plays
//    (IN_C 26 -> 30)
//  - wider networks: hidden 64 -> 128, value net gains a second hidden layer
//  - warm start from v3 checkpoints (old weights copied into the top-left block,
//    new units start near-silent so the v3 function is preserved at step 0)
//  - keeps v3 recipe: 8-game batch updates, LR decay, farmer reward shaping,
//    self-imitation, opponent mixing. Long training: 240k games/group across
//    multiple 120-minute machine runs (checkpoints resume).
// Pure JS, no deps.
const http = require('http');
const fs = require('fs');
const path = require('path');
const L = require('./league.js');
const T = L.T;

const PORT = parseInt(process.env.PORT || '25951', 10);
const AC_ID = process.env.AC_ID || '1';
const CKPT = process.env.CKPT ? path.resolve(process.env.CKPT) : path.join(__dirname, `v6-${AC_ID}-ckpt.json`);
const SEED_CKPT = process.env.SEED_CKPT ? path.resolve(process.env.SEED_CKPT) : path.join(__dirname, `v3-${AC_ID}-ckpt.json`);
const TRIO_CKPT = process.env.TRIO_CKPT ? path.resolve(process.env.TRIO_CKPT) : path.join(__dirname, `trio${AC_ID}-ckpt.json`);
const BASELINE_PATH = process.env.BASELINE ? path.resolve(process.env.BASELINE) : path.join(__dirname, 'baseline.json');
const TARGET_GAMES = parseInt(process.env.TARGET_GAMES || '150000', 10);
const CHAMP_L_CKPT = process.env.CHAMP_L_CKPT ? path.resolve(process.env.CHAMP_L_CKPT) : path.join(__dirname, '..', 'weights', 'v4-2-ckpt.json');
const CHAMP_F_CKPT = process.env.CHAMP_F_CKPT ? path.resolve(process.env.CHAMP_F_CKPT) : path.join(__dirname, '..', 'weights', 'v4-4-ckpt.json');
const EVAL_EVERY = parseInt(process.env.EVAL_EVERY || '10000', 10);
const BENCH_SECONDS = parseInt(process.env.BENCH_SECONDS || '0', 10);
const BATCH = parseInt(process.env.BATCH || '8', 10);
const BC_SAMPLES = 24, BC_COEF = 0.3, BUFFER_CAP = 20000;

const IN_S = 86, IN_C = 30, H = 128;
const IN_S_OLD = 35, IN_C_OLD = 26, H_OLD = 64; // v3 shapes for warm start
const GAMMA = 0.995, VF_COEF = 0.5;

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
  V.W2 = new Float32Array(H * H); V.b2 = new Float32Array(H);
  V.W3 = new Float32Array(H); V.b3 = new Float32Array(1);
  const sv = Math.sqrt(2 / (IN_S + H));
  for (let i = 0; i < V.W1.length; i++) V.W1[i] = rnd(sv);
  for (let i = 0; i < V.W2.length; i++) V.W2[i] = rnd(Math.sqrt(2 / (2 * H)));
  for (let i = 0; i < V.W3.length; i++) V.W3[i] = rnd(Math.sqrt(2 / H));
  const mk = obj => { const g = {}, m1 = {}, m2 = {}; for (const k in obj) { g[k] = new Float32Array(obj[k].length); m1[k] = new Float32Array(obj[k].length); m2[k] = new Float32Array(obj[k].length); } return { g, m1, m2 }; };
  return {
    name, P, V, optP: mk(P), optV: mk(V), adamT: 0,
    temp: 0.6, eps: 0.05, lrP: 0.0006, lrV: 0.001, gamesPlayed: 0,
    entNow: name === 'landlord' ? 0.002 : 0.004, batchCount: 0, buffer: []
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

// v4 warm start: copy v3 (35/26/64) weights into the top-left block of the
// wider (84/30/128) nets; new units start near-silent (output weights 0).
function warmStartV4(ac, seedModel) {
  if (!seedModel || !seedModel.P) return false;
  const oP = seedModel.P, oV = seedModel.V, P = ac.P, V = ac.V;
  for (let i = 0; i < IN_S * H; i++) P.W1s[i] = rnd(0.005);
  for (let i = 0; i < IN_C * H; i++) P.W1c[i] = rnd(0.005);
  for (let i = 0; i < H * H; i++) P.W2[i] = rnd(0.005);
  for (let i = 0; i < IN_S_OLD; i++) for (let j = 0; j < H_OLD; j++) P.W1s[i * H + j] = oP.W1s[i * H_OLD + j];
  for (let i = 0; i < IN_C_OLD; i++) for (let j = 0; j < H_OLD; j++) P.W1c[i * H + j] = oP.W1c[i * H_OLD + j];
  for (let j = 0; j < H_OLD; j++) P.b1[j] = oP.b1[j];
  for (let i = 0; i < H_OLD; i++) for (let j = 0; j < H_OLD; j++) P.W2[i * H + j] = oP.W2[i * H_OLD + j];
  for (let j = 0; j < H_OLD; j++) P.b2[j] = oP.b2[j];
  P.W3.fill(0);
  for (let j = 0; j < H_OLD; j++) P.W3[j] = oP.W3[j];
  P.b3[0] = oP.b3[0];
  if (oV) {
    for (let i = 0; i < IN_S * H; i++) V.W1[i] = rnd(0.005);
    for (let i = 0; i < IN_S_OLD; i++) for (let j = 0; j < H_OLD; j++) V.W1[i * H + j] = oV.W1[i * H_OLD + j];
    for (let j = 0; j < H_OLD; j++) V.b1[j] = oV.b1[j];
    V.W2.fill(0);
    for (let j = 0; j < H_OLD; j++) V.W2[j * H + j] = 1; // identity passthrough for old units
    V.b2.fill(0);
    V.W3.fill(0);
    for (let j = 0; j < H_OLD; j++) V.W3[j] = oV.W2[j];
    V.b3[0] = oV.b2[0];
  }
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
  // v4: full card counting. unseen = deck - my hand - played = opponents' hands combined.
  const unseen = new Int8Array(18);
  let unseenQuads = 0, unseenMax = 0;
  for (let r = 3; r <= 17; r++) {
    const total = r <= 15 ? 4 : 1;
    unseen[r] = Math.max(0, total - hand[r] - played[r]);
    xs[35 + (r - 3)] = played[r] / 4;
    xs[50 + (r - 3)] = unseen[r] / 4;
    if (r <= 15 && unseen[r] === 4) unseenQuads++;
    if (unseen[r] > 0) unseenMax = r;
  }
  const rocketUnseen = unseen[16] > 0 && unseen[17] > 0 ? 1 : 0;
  xs[65] = unseenQuads / 4;
  xs[66] = rocketUnseen;
  xs[67] = (unseen[15] + unseen[16] + unseen[17]) / 6;
  xs[68] = Math.min(unseenQuads + rocketUnseen, 3) / 3;
  if (last) xs[69 + last.t] = 1;
  // v6: endgame lead context (leading while the key opponent is nearly out)
  xs[84] = !last && oppMin === 1 ? 1 : 0;
  xs[85] = !last && oppMin === 2 ? 1 : 0;
  return { xs, isL, partner, partnerN, oppMin, unseenMax };
}

function candFeatures(mv, ctx, sf) {
  const myN = ctx.counts[ctx.seat];
  const isPass = mv.t === T.PASS;
  const isBomb = mv.t === T.BOMB || mv.t === T.ROCKET;
  let breaksBomb = 0;
  if (!isPass && !isBomb) for (const [r] of mv.use) if (ctx.hand[r] === 4) { breaksBomb = 1; break; }
  // v4: post-move hand structure
  let afterBombs = 0, afterSingles = 0, usesControl = 0;
  if (!isPass) {
    const after = Int8Array.from(ctx.hand);
    for (const [r, k] of mv.use) { after[r] -= k; if (r >= 15) usesControl = 1; }
    for (let r = 3; r <= 15; r++) { if (after[r] === 4) afterBombs++; if (after[r] === 1) afterSingles++; }
    if (after[16] && after[17]) afterBombs++;
    if (after[16] === 1) afterSingles++;
    if (after[17] === 1) afterSingles++;
  }
  const feats = [[mv.t, 1], [15, mv.rank / 17], [16, mv.len / 12], [17, mv.n / 20],
    [18, mv.n === myN && mv.n > 0 ? 1 : 0], [19, isPass ? 1 : 0],
    [20, !isPass && sf.xs[28] ? 1 : 0],                                  // beats partner's trick
    [21, isPass && sf.xs[28] && sf.partnerN <= 5 ? 1 : 0],               // pass lets partner keep trick near end
    [22, isBomb && sf.oppMin <= 3 ? 1 : 0],                              // bomb vs opponent threat
    [23, !isPass && myN - mv.n === 1 ? 1 : 0],                           // leaves 1 card
    [24, !isPass && myN - mv.n === 2 ? 1 : 0],                           // leaves 2 cards
    [25, breaksBomb],
    [26, Math.min(afterBombs, 3) / 3],                                   // bombs kept after move
    [27, Math.min(afterSingles, 10) / 10],                               // loose singles after move
    [28, !isPass && mv.rank > sf.unseenMax ? 1 : 0],                     // control play (nothing unseen beats it)
    [29, usesControl]];                                                  // spends 2/joker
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
  const h1 = new Float32Array(H);
  for (let j = 0; j < H; j++) {
    let s = V.b1[j];
    for (let i = 0; i < IN_S; i++) if (xs[i]) s += xs[i] * V.W1[i * H + j];
    h1[j] = Math.tanh(s);
  }
  const h2 = new Float32Array(H);
  for (let j = 0; j < H; j++) {
    let s = V.b2[j];
    for (let i = 0; i < H; i++) s += h1[i] * V.W2[i * H + j];
    h2[j] = Math.tanh(s);
  }
  let out = V.b3[0];
  for (let i = 0; i < H; i++) out += h2[i] * V.W3[i];
  return { v: Math.tanh(out), h1, h2 };
}

function backwardStep(ac, step, adv, target, vfWeight) {
  const P = ac.P, G = ac.optP.g;
  const { xs, candsFeats, fwd, probs, chosen } = step;
  const n = candsFeats.length;
  let ent = 0; for (let i = 0; i < n; i++) if (probs[i] > 0) ent -= probs[i] * Math.log(probs[i]);
  const dh1Sum = new Float32Array(H);
  for (let ci = 0; ci < n; ci++) {
    const p = probs[ci];
    const coeff = adv * (p - (ci === chosen ? 1 : 0)) + (p > 0 ? ac.entNow * p * (Math.log(p) + ent) : 0);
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
  if (vfWeight === 0) return;
  const VG = ac.optV.g;
  const dv = VF_COEF * (step.v - target) * (1 - step.v * step.v);
  VG.b3[0] += dv;
  const dh1v = new Float32Array(H);
  for (let j = 0; j < H; j++) {
    VG.W3[j] += dv * step.vh2[j];
    const dh2 = dv * ac.V.W3[j] * (1 - step.vh2[j] * step.vh2[j]);
    VG.b2[j] += dh2;
    for (let i = 0; i < H; i++) {
      VG.W2[i * H + j] += step.vh1[i] * dh2;
      dh1v[i] += ac.V.W2[i * H + j] * dh2;
    }
  }
  for (let i = 0; i < H; i++) {
    const dh = dh1v[i] * (1 - step.vh1[i] * step.vh1[i]);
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
  // v6 shaping: endgame lead discipline (symmetric for landlord and farmers).
  // Leading a single while the key opponent holds 1 card lets them beat it and
  // go out; a non-single lead cannot be beaten by a 1-card hand. Forced
  // single-only hands are not punished.
  let shaping = 0;
  {
    const mv = moves[chosen];
    const isPass = mv.t === T.PASS;
    const oppMin = ctx.seat === ctx.landlord
      ? Math.min(ctx.counts[(ctx.landlord + 1) % 3], ctx.counts[(ctx.landlord + 2) % 3])
      : ctx.counts[ctx.landlord];
    if (!ctx.last && !isPass) {
      const hasNonSingle = moves.some(m => m.t !== T.SINGLE);
      const isBigJoker = mv.t === T.SINGLE && mv.rank === 17;
      if (hasNonSingle) {
        if (oppMin === 1) shaping += mv.t !== T.SINGLE ? 0.10 : (isBigJoker ? 0.02 : -0.10);
        else if (oppMin === 2) shaping += mv.t !== T.SINGLE ? 0.03 : (isBigJoker ? 0 : -0.03);
      }
    }
    if (ctx.seat !== ctx.landlord) {
      const lastByPartner = ctx.last && ctx.lastPlayer === sf.partner;
      if (lastByPartner && !isPass) shaping -= 0.03; // beat partner's trick
    }
  }
  return { chosen, step: { xs: sf.xs, candsFeats, fwd, probs, chosen, v: vf.v, vh1: vf.h1, vh2: vf.h2, shaping } };
}

// choosers[seat] = (ctx, moves) => {chosen, step?}
function shuffledDeck() {
  const deck = [];
  for (let r = 3; r <= 15; r++) for (let k = 0; k < 4; k++) deck.push(r);
  deck.push(16, 17);
  for (let i = deck.length - 1; i > 0; i--) { const j = (Math.random() * (i + 1)) | 0; [deck[i], deck[j]] = [deck[j], deck[i]]; }
  return deck;
}
function dealFromDeck(deck, forced) {
  // forced: {seat: [ranks]} removed from deck and given to seat; rest dealt round-robin to 17 each + bottom 3
  const rest = deck.slice();
  const hands = [new Int8Array(18), new Int8Array(18), new Int8Array(18)];
  const counts = [0, 0, 0];
  for (const seat in forced) {
    for (const r of forced[seat]) {
      const i = rest.indexOf(r); if (i < 0) return null;
      rest.splice(i, 1); hands[seat][r]++; counts[seat]++;
    }
  }
  let idx = 0;
  for (let s = 0; s < 3; s++) while (counts[s] < 17) { hands[s][rest[idx++]]++; counts[s]++; }
  return { hands, bottom: [rest[idx], rest[idx + 1], rest[idx + 2]] };
}
function curriculumDeal() {
  const p = progress();
  const scale = p < 0.5 ? 1 : Math.max(0, 1 - (p - 0.5) / 0.3); // anneal enriched share to 0 by 80%
  const roll = Math.random();
  const deck = shuffledDeck();
  if (roll < 0.25 * scale) {
    // plane-enriched: one farmer gets two consecutive triples + 2 single wings
    const seat = Math.random() < 0.5 ? 1 : 2;
    const r = 3 + ((Math.random() * 11) | 0); // 3..13, r+1 <= 14
    const wings = [];
    const pool = deck.filter(x => x !== r && x !== r + 1 && x < 16);
    wings.push(pool[(Math.random() * pool.length) | 0]);
    let w2 = pool[(Math.random() * pool.length) | 0];
    if (w2 === wings[0]) w2 = pool[(pool.indexOf(w2) + 7) % pool.length];
    wings.push(w2);
    const d = dealFromDeck(deck, { [seat]: [r, r, r, r + 1, r + 1, r + 1, wings[0], wings[1]] });
    if (d) return d;
  } else if (roll < 0.5 * scale) {
    // bomb-enriched: landlord bomb; 65% a farmer holds a higher bomb or rocket
    const rl = 3 + ((Math.random() * 10) | 0); // 3..12
    const forced = { 0: [rl, rl, rl, rl] };
    if (Math.random() < 0.65) {
      const seat = Math.random() < 0.5 ? 1 : 2;
      if (Math.random() < 0.3) forced[seat] = [16, 17];
      else { const rf = rl + 1 + ((Math.random() * (15 - rl)) | 0); forced[seat] = [rf, rf, rf, rf]; }
    }
    const d = dealFromDeck(deck, forced);
    if (d) return d;
  }
  return dealFromDeck(deck, {}) || L.deal();
}
function playGame(landlord, choosers, record, dealFn) {
  const { hands, bottom } = (dealFn || L.deal)();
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

let seedLandlordFrozen = null;
function loadOld() {
  try {
    const data = JSON.parse(fs.readFileSync(TRIO_CKPT, 'utf8'));
    oldTrio = {};
    for (const name of ['landlord', 'farmerA', 'farmerB']) {
      const m = L.makeModel('old-' + name, { temp: 1, eps: 0, lr: 0, frozen: true });
      L.loadParams(m, data.models[name].params);
      oldTrio[name] = m;
    }
    console.log('old trio loaded (trio games=' + data.games + ')');
  } catch (e) { console.log('old trio load failed: ' + e.message); }
  try {
    const seedL = JSON.parse(fs.readFileSync(CHAMP_L_CKPT, 'utf8'));
    const seedF = JSON.parse(fs.readFileSync(CHAMP_F_CKPT, 'utf8'));
    loadAC(models.landlord, seedL.models.landlord);
    loadAC(models.farmerA, seedF.models.farmerA);
    loadAC(models.farmerB, seedF.models.farmerB);
    for (const name of ['landlord', 'farmerA', 'farmerB']) {
      models[name].adamT = 0; // fresh optimizer for new phase
      models[name].gamesPlayed = 0;
    }
    seedLandlordFrozen = makeAC('seed-landlord-frozen');
    loadAC(seedLandlordFrozen, seedL.models.landlord);
    // v6: new feature rows (84,85) start silent so warm-start reproduces the champion
    for (const ac of [models.landlord, models.farmerA, models.farmerB, seedLandlordFrozen]) {
      for (let j = 0; j < H; j++) { ac.P.W1s[84 * H + j] = 0; ac.P.W1s[85 * H + j] = 0; ac.V.W1[84 * H + j] = 0; ac.V.W1[85 * H + j] = 0; }
    }
    stats.warmStarted = true;
    console.log('v6 champion warm-start: landlord ' + CHAMP_L_CKPT + ' farmers ' + CHAMP_F_CKPT);
  } catch (e) { console.log('seed load failed: ' + e.message); }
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
function progress() { return Math.min(stats.games / TARGET_GAMES, 1); }

function bcUpdate(ac) {
  // self-imitation: clone actions from farmer-won games
  if (!ac.buffer.length) return;
  for (let s = 0; s < BC_SAMPLES; s++) {
    const item = ac.buffer[(Math.random() * ac.buffer.length) | 0];
    const fwd = forwardPolicy(ac, item.xs, item.candsFeats);
    const scores = fwd.scores;
    let mx = -Infinity; for (let i = 0; i < scores.length; i++) if (scores[i] > mx) mx = scores[i];
    const probs = new Float32Array(scores.length);
    let sum = 0;
    for (let i = 0; i < scores.length; i++) { probs[i] = Math.exp(scores[i] - mx); sum += probs[i]; }
    for (let i = 0; i < probs.length; i++) probs[i] /= sum;
    backwardStep(ac, { xs: item.xs, candsFeats: item.candsFeats, fwd, probs, chosen: item.chosen, v: 0, vh1: null, vh2: null }, BC_COEF, 0, 0);
  }
}

function maybeStep(ac) {
  ac.batchCount++;
  if (ac.batchCount < BATCH) return;
  ac.batchCount = 0;
  const p = progress();
  ac.lrP = 0.00025 * (1 - 0.68 * p);
  ac.lrV = 0.0005 * (1 - 0.5 * p);
  ac.entNow = ac.name === 'landlord' ? 0.002 : 0.004 - 0.003 * p;
  if (ac.name !== 'landlord') bcUpdate(ac);
  ac.adamT++;
  adamApply(ac.P, ac.optP, ac.lrP, ac.adamT);
  adamApply(ac.V, ac.optV, ac.lrV, ac.adamT);
}

function trainOneGame() {
  // opponent mix: landlord seat trainable 50%, frozen landlord 50%
  const trainableLandlord = Math.random() < 0.5 || !oldTrio;
  let landlordChooser;
  if (trainableLandlord) {
    landlordChooser = (ctx, moves) => acChoose(models.landlord, ctx, moves, 'sample');
  } else {
    const fr = Math.random();
    if (seedLandlordFrozen && fr < 0.5) landlordChooser = newChooser(seedLandlordFrozen);
    else landlordChooser = oldChooser((baseline && fr >= 0.85) ? baseline : oldTrio.landlord);
  }
  const choosers = [landlordChooser,
    (ctx, moves) => acChoose(models.farmerA, ctx, moves, 'sample'),
    (ctx, moves) => acChoose(models.farmerB, ctx, moves, 'sample')];
  const res = playGame(0, choosers, true);
  const landlordWon = res.winner === 0;
  const shapeScale = 1;
  for (let seat = 0; seat < 3; seat++) {
    if (seat === 0 && !trainableLandlord) continue;
    const ac = seatModels[seat];
    const reward = seat === 0 ? (landlordWon ? 1 : -1) : (landlordWon ? -1 : 1);
    const steps = res.traj[seat];
    let G = reward;
    for (let t = steps.length - 1; t >= 0; t--) {
      const target = G + (steps[t].shaping || 0) * shapeScale;
      const adv = target - steps[t].v;
      backwardStep(ac, steps[t], adv, target, 1);
      G = G * GAMMA + (steps[t].shaping || 0) * shapeScale * GAMMA;
    }
    if (seat !== 0 && !landlordWon) {
      for (const st of steps) {
        const item = { xs: st.xs, candsFeats: st.candsFeats, chosen: st.chosen };
        if (ac.buffer.length < BUFFER_CAP) ac.buffer.push(item);
        else ac.buffer[(Math.random() * BUFFER_CAP) | 0] = item;
      }
    }
    ac.gamesPlayed++;
    maybeStep(ac);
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

function diagStats(landlordChooser, farmerChoosers, games) {
  const D = { decisions: 0, planeOpp: 0, planeChosen: 0, planeOppLead: 0, planeChosenLead: 0, bombOppL: 0, counterOpp: 0, counterChosen: 0, ge7Opp: 0, ge7Chosen: 0, farmerWins: 0, leadL1: 0, leadL1Choice: 0, leadSingleAvoidableL1: 0, leadL2Choice: 0, leadSingleAvoidableL2: 0 };
  const isPlane = t => t === T.PLANE || t === T.PLANE1 || t === T.PLANE2;
  const isBomb = t => t === T.BOMB || t === T.ROCKET;
  const wrap = base => (ctx, moves) => {
    const res = base(ctx, moves); const mv = moves[res.chosen];
    D.decisions++;
    if (moves.some(m => isPlane(m.t))) { D.planeOpp++; if (!ctx.last) { D.planeOppLead++; if (isPlane(mv.t)) D.planeChosenLead++; } if (isPlane(mv.t)) D.planeChosen++; }
    if (!ctx.last) {
      const lc = ctx.counts[ctx.landlord];
      const hasNS = moves.some(m => m.t !== T.SINGLE);
      if (lc === 1) { D.leadL1++; if (hasNS) { D.leadL1Choice++; if (mv.t === T.SINGLE) D.leadSingleAvoidableL1++; } }
      else if (lc === 2 && hasNS) { D.leadL2Choice++; if (mv.t === T.SINGLE) D.leadSingleAvoidableL2++; }
    }
    if (ctx.last && isBomb(ctx.last.t) && ctx.lastPlayer === ctx.landlord) {
      D.bombOppL++;
      if (moves.some(m => isBomb(m.t))) { D.counterOpp++; if (isBomb(mv.t)) D.counterChosen++; if (ctx.counts[ctx.landlord] >= 7) { D.ge7Opp++; if (isBomb(mv.t)) D.ge7Chosen++; } }
    }
    return res;
  };
  const choosers = [landlordChooser, wrap(farmerChoosers[0]), wrap(farmerChoosers[1])];
  for (let g = 0; g < games; g++) { const res = playGame(0, choosers, false); if (res.winner !== 0) D.farmerWins++; }
  const r3 = x => +x.toFixed(3);
  return {
    farmerWinRate: r3(D.farmerWins / games),
    planeChooseRate: D.planeOpp ? r3(D.planeChosen / D.planeOpp) : null,
    planeChooseLeadRate: D.planeOppLead ? r3(D.planeChosenLead / D.planeOppLead) : null,
    planeOpp: D.planeOpp,
    counterRate: D.counterOpp ? r3(D.counterChosen / D.counterOpp) : null,
    counterRateGe7: D.ge7Opp ? r3(D.ge7Chosen / D.ge7Opp) : null,
    counterOpp: D.counterOpp, counterAvailRate: D.bombOppL ? r3(D.counterOpp / D.bombOppL) : null,
    avoidableSingleLeadRateL1: D.leadL1Choice ? r3(D.leadSingleAvoidableL1 / D.leadL1Choice) : null, leadL1Choice: D.leadL1Choice,
    avoidableSingleLeadRateL2: D.leadL2Choice ? r3(D.leadSingleAvoidableL2 / D.leadL2Choice) : null, leadL2Choice: D.leadL2Choice
  };
}
function runEval() {
  const G = 1000;
  const ev = { games: stats.games };
  ev.selfLandlordWinRate = +evalMatch(newChooser(models.landlord), [newChooser(models.farmerA), newChooser(models.farmerB)], G).toFixed(3);
  if (seedLandlordFrozen) {
    ev.champLandlordVsNewFarmers = +evalMatch(newChooser(seedLandlordFrozen), [newChooser(models.farmerA), newChooser(models.farmerB)], G).toFixed(3);
    ev.diagVsChamp = diagStats(newChooser(seedLandlordFrozen), [newChooser(models.farmerA), newChooser(models.farmerB)], G);
  }
  if (oldTrio) {
    ev.oldLandlordVsNewFarmers = +evalMatch(oldChooser(oldTrio.landlord), [newChooser(models.farmerA), newChooser(models.farmerB)], G).toFixed(3);
    ev.newLandlordVsOldFarmers = +evalMatch(newChooser(models.landlord), [oldChooser(oldTrio.farmerA), oldChooser(oldTrio.farmerB)], G).toFixed(3);
  }
  stats.evalHistory.push(ev);
  return ev;
}

function statusJson() {
  const elapsed = (Date.now() - stats.startTime) / 1000;
  return {
    acId: AC_ID, games: stats.games, targetGames: TARGET_GAMES, done: stats.done, warmStarted: stats.warmStarted,
    batch: BATCH, lrP: +models.farmerA.lrP.toFixed(6), bufferA: models.farmerA.buffer.length, bufferB: models.farmerB.buffer.length,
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
