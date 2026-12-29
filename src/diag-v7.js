'use strict';
// Dou Dizhu v7: exploiter adversarial training + per-seat history features.
//  - IN_S 86 -> 98: 12 new features from per-seat played-card history
//    (who has spent high/control cards, who bombed, who passes a lot).
//  - Hard endgame rule is INSIDE acChoose for training and eval: when leading
//    and the key opponent holds exactly 1 card and a non-single exists,
//    candidates are restricted to non-singles before scoring/sampling, so
//    logprobs are computed on the filtered set (same rule as final config).
//  - No reward shaping (v5/v6 shaping failed twice); pure outcome + value
//    baseline, 8-game batch, farmer self-imitation, entropy decay (v4 recipe).
//  - PHASE=exploiter: train landlord only vs frozen champion farmers.
//    PHASE=farmers: train trio; landlord seat 50% trainable / 50% frozen
//    (frozen mix: champion landlord 60% + exploiter 40%).
//  - Warm start champion trio (84-dim weights prefix-copied; rows 84..97
//    zeroed so step-0 function equals champion+rule exactly).
// Pure JS, no deps. Requires ./league.js (T, genMoves, deal).
const http = require('http');
const fs = require('fs');
const path = require('path');
const L = require('./league.js');
const T = L.T;

const PHASE = process.env.PHASE || 'farmers'; // 'exploiter' | 'farmers'
const PORT = parseInt(process.env.PORT || '25981', 10);
const AC_ID = process.env.AC_ID || '1';
const CKPT = process.env.CKPT ? path.resolve(process.env.CKPT)
  : path.join(__dirname, PHASE === 'exploiter' ? 'v7-exploiter-ckpt.json' : `v7-${AC_ID}-ckpt.json`);
const CHAMP_L_CKPT = process.env.CHAMP_L_CKPT ? path.resolve(process.env.CHAMP_L_CKPT) : path.join(__dirname, '..', 'weights', 'v4-2-ckpt.json');
const CHAMP_F_CKPT = process.env.CHAMP_F_CKPT ? path.resolve(process.env.CHAMP_F_CKPT) : path.join(__dirname, '..', 'weights', 'v4-4-ckpt.json');
const EXPLOITER_CKPT = process.env.EXPLOITER_CKPT ? path.resolve(process.env.EXPLOITER_CKPT) : path.join(__dirname, 'v7-exploiter-ckpt.json');
const TARGET_GAMES = parseInt(process.env.TARGET_GAMES || (PHASE === 'exploiter' ? '60000' : '200000'), 10);
const EVAL_EVERY = parseInt(process.env.EVAL_EVERY || '10000', 10);
const EVAL_GAMES = parseInt(process.env.EVAL_GAMES || '1000', 10);
const BENCH_SECONDS = parseInt(process.env.BENCH_SECONDS || '0', 10);
const BATCH = parseInt(process.env.BATCH || '8', 10);
const LR_P0 = parseFloat(process.env.LR_P0 || (PHASE === 'exploiter' ? '0.0004' : '0.00035'));
const LR_P1 = parseFloat(process.env.LR_P1 || (PHASE === 'exploiter' ? '0.00012' : '0.0001'));
const LR_V0 = parseFloat(process.env.LR_V0 || (PHASE === 'exploiter' ? '0.0006' : '0.0005'));
const LR_V1 = parseFloat(process.env.LR_V1 || (PHASE === 'exploiter' ? '0.0003' : '0.00025'));
const BC_SAMPLES = 24, BC_COEF = 0.3, BUFFER_CAP = 20000;

const IN_S = 98, IN_C = 30, H = 128;
const GAMMA = 0.995, VF_COEF = 0.5;

function rnd(s) { return (Math.random() * 2 - 1) * s; }
function handCount(c) { let n = 0; for (let r = 3; r <= 17; r++) n += c[r]; return n; }

// ---------- AC model (identical shapes to ac6 except IN_S) ----------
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
    temp: 0.6, eps: 0.05, lrP: LR_P0, lrV: LR_V0, gamesPlayed: 0,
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
// champion weights are 84-dim; rows 84..97 (v6 endgame ctx + v7 history)
// start silent so the warm-started net reproduces champion+rule at step 0.
function zeroNewRows(ac) {
  for (let r = 84; r < IN_S; r++) for (let j = 0; j < H; j++) { ac.P.W1s[r * H + j] = 0; ac.V.W1[r * H + j] = 0; }
}

// ---------- Features ----------
function stateFeatures(ctx) {
  const { hand, seat, landlord, counts, last, lastPlayer, played, bombsPlayed, turns } = ctx;
  const xs = new Float32Array(IN_S);
  const isL = seat === landlord;
  const partner = isL ? -1 : (seat === (landlord + 1) % 3 ? (landlord + 2) % 3 : (landlord + 1) % 3);
  const myN = counts[seat];
  const nextN = counts[(seat + 1) % 3], prevN = counts[(seat + 2) % 3];
  for (let r = 3; r <= 17; r++) xs[r - 3] = hand[r] / 4;
  xs[15] = isL ? 1 : 0;
  xs[16] = myN / 20; xs[17] = nextN / 20; xs[18] = prevN / 20;
  xs[19] = last ? 0 : 1;
  xs[20] = last ? last.rank / 17 : 0;
  xs[21] = last ? last.len / 12 : 0;
  xs[22] = last && (last.t === T.BOMB || last.t === T.ROCKET) ? 1 : 0;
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
  const unseen2 = 4 - hand[15] - played[15];
  const unseenJ = (1 - hand[16] - played[16]) + (1 - hand[17] - played[17]);
  xs[32] = Math.max(0, unseen2 + unseenJ) / 6;
  let myBombs = 0; for (let r = 3; r <= 15; r++) if (hand[r] === 4) myBombs++;
  if (hand[16] && hand[17]) myBombs++;
  xs[33] = Math.min(myBombs, 3) / 3;
  xs[34] = Math.min(turns, 60) / 60;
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
  xs[84] = !last && oppMin === 1 ? 1 : 0;
  xs[85] = !last && oppMin === 2 ? 1 : 0;
  // v7: per-seat played history (ctx.playedBy[seat][rank], bombsBy, passBy).
  // high = A/2/jokers spent (rank>=14); control = 2/jokers spent (rank>=15).
  const pb = ctx.playedBy, bb = ctx.bombsBy, psb = ctx.passBy;
  if (pb) {
    const nxt = (seat + 1) % 3, prv = (seat + 2) % 3;
    const high = s => pb[s][14] + pb[s][15] + pb[s][16] + pb[s][17];
    const ctrl = s => pb[s][15] + pb[s][16] + pb[s][17];
    xs[86] = high(nxt) / 8;                                   // next seat high cards spent
    xs[87] = high(prv) / 8;                                   // prev seat high cards spent
    xs[88] = Math.min(bb[nxt], 3) / 3;                        // next seat bombs spent
    xs[89] = Math.min(bb[prv], 3) / 3;                        // prev seat bombs spent
    xs[90] = partner >= 0 ? high(partner) / 8 : 0;            // partner high spent (farmer only)
    xs[91] = (isL ? (high((landlord + 1) % 3) + high((landlord + 2) % 3)) / 16
                  : high(landlord) / 8);                      // opposing side high spent
    xs[92] = Math.min(psb[nxt], 10) / 10;                     // next seat passes
    xs[93] = Math.min(psb[prv], 10) / 10;                     // prev seat passes
    xs[94] = partner >= 0 ? Math.min(psb[partner], 10) / 10 : 0; // partner passes
    xs[95] = ctrl(nxt) / 6;                                   // next seat control spent
    xs[96] = ctrl(prv) / 6;                                   // prev seat control spent
    xs[97] = Math.min(isL ? bb[(landlord + 1) % 3] + bb[(landlord + 2) % 3] : bb[landlord], 3) / 3; // opposing bombs spent
  }
  return { xs, isL, partner, partnerN, oppMin, unseenMax };
}

function candFeatures(mv, ctx, sf) {
  const myN = ctx.counts[ctx.seat];
  const isPass = mv.t === T.PASS;
  const isBomb = mv.t === T.BOMB || mv.t === T.ROCKET;
  let breaksBomb = 0;
  if (!isPass && !isBomb) for (const [r] of mv.use) if (ctx.hand[r] === 4) { breaksBomb = 1; break; }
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
    [20, !isPass && sf.xs[28] ? 1 : 0],
    [21, isPass && sf.xs[28] && sf.partnerN <= 5 ? 1 : 0],
    [22, isBomb && sf.oppMin <= 3 ? 1 : 0],
    [23, !isPass && myN - mv.n === 1 ? 1 : 0],
    [24, !isPass && myN - mv.n === 2 ? 1 : 0],
    [25, breaksBomb],
    [26, Math.min(afterBombs, 3) / 3],
    [27, Math.min(afterSingles, 10) / 10],
    [28, !isPass && mv.rank > sf.unseenMax ? 1 : 0],
    [29, usesControl]];
  return feats;
}

// ---------- Forward / backward (from ac6) ----------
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

// ---------- Choice with hard rule ----------
function acChoose(ac, ctx, moves, mode) {
  // hard rule: leading & key opponent == 1 card & non-single exists ->
  // restrict candidates to non-singles (all seats, training and eval).
  let keep = null;
  if (!ctx.last) {
    const oppMin = ctx.seat === ctx.landlord
      ? Math.min(ctx.counts[(ctx.landlord + 1) % 3], ctx.counts[(ctx.landlord + 2) % 3])
      : ctx.counts[ctx.landlord];
    if (oppMin === 1) {
      const k = [];
      moves.forEach((m, i) => { if (m.t !== T.SINGLE) k.push(i); });
      if (k.length && k.length < moves.length) keep = k;
    }
  }
  const candMoves = keep ? keep.map(i => moves[i]) : moves;
  const sf = stateFeatures(ctx);
  const candsFeats = candMoves.map(mv => candFeatures(mv, ctx, sf));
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
    chosen = (Math.random() * candMoves.length) | 0;
  } else {
    let r = Math.random(); chosen = probs.length - 1;
    for (let i = 0; i < probs.length; i++) { r -= probs[i]; if (r <= 0) { chosen = i; break; } }
  }
  const vf = forwardValue(ac, sf.xs);
  return {
    chosen: keep ? keep[chosen] : chosen,
    step: { xs: sf.xs, candsFeats, fwd, probs, chosen, v: vf.v, vh1: vf.h1, vh2: vf.h2, shaping: 0 }
  };
}

// ---------- Game (ac6 playGame + per-seat history tracking) ----------
function playGame(landlord, choosers, record) {
  const { hands, bottom } = L.deal();
  for (const r of bottom) hands[landlord][r]++;
  const played = new Int8Array(18);
  const playedBy = [new Int8Array(18), new Int8Array(18), new Int8Array(18)];
  const bombsBy = [0, 0, 0], passBy = [0, 0, 0];
  let bombsPlayed = 0, prevTrickWinner = -1;
  let cur = landlord, last = null, lastPlayer = -1, passStreak = 0, turns = 0;
  const traj = [[], [], []];
  const moveLog = [];
  while (turns < 600) {
    turns++;
    const hand = hands[cur];
    const moves = L.genMoves(hand, last);
    const counts = [handCount(hands[0]), handCount(hands[1]), handCount(hands[2])];
    const ctx = { hand, seat: cur, landlord, counts, last, lastPlayer, played, bombsPlayed, turns, prevTrickWinner, playedBy, bombsBy, passBy };
    const res = choosers[cur](ctx, moves);
    const mv = moves[res.chosen];
    if (record && res.step) traj[cur].push(res.step);
    moveLog.push({ seat: cur, t: mv.t, lastT: last ? last.t : -1, lastPlayer });
    if (mv.t === T.PASS) {
      passBy[cur]++;
      passStreak++;
      if (passStreak >= 2) { prevTrickWinner = lastPlayer; last = null; cur = lastPlayer; passStreak = 0; continue; }
    } else {
      for (const [r, k] of mv.use) { hand[r] -= k; played[r] += k; playedBy[cur][r] += k; }
      if (mv.t === T.BOMB || mv.t === T.ROCKET) { bombsPlayed++; bombsBy[cur]++; }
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
let champLandlord = null, champFarmerA = null, champFarmerB = null, exploiter = null;
const stats = { games: 0, turns: 0, startTime: Date.now(), evalHistory: [], done: false, warmStarted: false };

function loadChamp() {
  const seedL = JSON.parse(fs.readFileSync(CHAMP_L_CKPT, 'utf8'));
  const seedF = JSON.parse(fs.readFileSync(CHAMP_F_CKPT, 'utf8'));
  loadAC(models.landlord, seedL.models.landlord);
  loadAC(models.farmerA, seedF.models.farmerA);
  loadAC(models.farmerB, seedF.models.farmerB);
  champLandlord = makeAC('champ-landlord'); loadAC(champLandlord, seedL.models.landlord);
  champFarmerA = makeAC('champ-farmerA'); loadAC(champFarmerA, seedF.models.farmerA);
  champFarmerB = makeAC('champ-farmerB'); loadAC(champFarmerB, seedF.models.farmerB);
  for (const ac of [models.landlord, models.farmerA, models.farmerB, champLandlord, champFarmerA, champFarmerB]) {
    zeroNewRows(ac); ac.adamT = 0; ac.gamesPlayed = 0;
  }
  stats.warmStarted = true;
  console.log('v7 champion warm-start: landlord ' + CHAMP_L_CKPT + ' farmers ' + CHAMP_F_CKPT);
  if (PHASE === 'farmers') {
    try {
      const ex = JSON.parse(fs.readFileSync(EXPLOITER_CKPT, 'utf8'));
      exploiter = makeAC('exploiter');
      loadAC(exploiter, ex.models.landlord); // 98-dim already; no row zeroing
      console.log('v7 exploiter loaded: ' + EXPLOITER_CKPT + ' games=' + ex.games);
    } catch (e) { console.log('exploiter load failed (frozen mix falls back to champion): ' + e.message); }
  }
}

function saveCkpt() {
  try {
    const data = { games: stats.games, turns: stats.turns, phase: PHASE, evalHistory: stats.evalHistory.slice(-100), models: {} };
    for (const name of Object.keys(models)) data.models[name] = dumpAC(models[name]);
    fs.writeFileSync(CKPT, JSON.stringify(data));
  } catch (e) { /* ignore */ }
}
function loadCkpt() {
  try {
    if (!fs.existsSync(CKPT)) return false;
    const data = JSON.parse(fs.readFileSync(CKPT, 'utf8'));
    if (!data.games) return false;
    stats.games = data.games; stats.turns = data.turns || 0;
    stats.evalHistory = data.evalHistory || [];
    for (const name of Object.keys(models)) loadAC(models[name], data.models && data.models[name]);
    console.log('v7 checkpoint loaded: games=' + stats.games);
    return true;
  } catch (e) { console.log('v7 ckpt load failed: ' + e.message); return false; }
}

// ---------- Training ----------
function progress() { return Math.min(stats.games / TARGET_GAMES, 1); }

function bcUpdate(ac) {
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
  ac.lrP = LR_P0 + (LR_P1 - LR_P0) * p;
  ac.lrV = LR_V0 + (LR_V1 - LR_V0) * p;
  ac.entNow = ac.name === 'landlord' ? 0.002 : 0.004 - 0.003 * p;
  if (ac.name !== 'landlord') bcUpdate(ac);
  ac.adamT++;
  adamApply(ac.P, ac.optP, ac.lrP, ac.adamT);
  adamApply(ac.V, ac.optV, ac.lrV, ac.adamT);
}

function sampleChooser(ac) { return (ctx, moves) => acChoose(ac, ctx, moves, 'sample'); }
function greedyChooser(ac) { return (ctx, moves) => acChoose(ac, ctx, moves, 'greedy'); }

function trainOneGame() {
  let choosers, trainSeats;
  if (PHASE === 'exploiter') {
    // train landlord only vs frozen champion farmers (sampled, temp 0.6)
    choosers = [sampleChooser(models.landlord), sampleChooser(champFarmerA), sampleChooser(champFarmerB)];
    trainSeats = [0];
  } else {
    const trainableLandlord = Math.random() < 0.5;
    let landlordChooser;
    if (trainableLandlord) landlordChooser = sampleChooser(models.landlord);
    else if (exploiter && Math.random() >= 0.6) landlordChooser = sampleChooser(exploiter);
    else landlordChooser = sampleChooser(champLandlord);
    choosers = [landlordChooser, sampleChooser(models.farmerA), sampleChooser(models.farmerB)];
    trainSeats = trainableLandlord ? [0, 1, 2] : [1, 2];
  }
  const res = playGame(0, choosers, true);
  const landlordWon = res.winner === 0;
  for (const seat of trainSeats) {
    const ac = seatModels[seat];
    const reward = seat === 0 ? (landlordWon ? 1 : -1) : (landlordWon ? -1 : 1);
    const steps = res.traj[seat];
    let G = reward;
    for (let t = steps.length - 1; t >= 0; t--) {
      const adv = G - steps[t].v;
      backwardStep(ac, steps[t], adv, G, 1);
      G = G * GAMMA;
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
function evalMatch(landlordChooser, farmerChoosers, games) {
  let landlordWins = 0;
  const choosers = [landlordChooser, farmerChoosers[0], farmerChoosers[1]];
  for (let g = 0; g < games; g++) {
    const res = playGame(0, choosers, false);
    if (res.winner === 0) landlordWins++;
  }
  return landlordWins / games;
}

function diagStats(landlordChooser, farmerChoosers, games) {
  const D = { planeOpp: 0, planeChosen: 0, counterOpp: 0, counterChosen: 0, farmerWins: 0, leadL1Choice: 0, leadSingleAvoidableL1: 0 };
  const isPlane = t => t === T.PLANE || t === T.PLANE1 || t === T.PLANE2;
  const isBomb = t => t === T.BOMB || t === T.ROCKET;
  const wrap = base => (ctx, moves) => {
    const res = base(ctx, moves); const mv = moves[res.chosen];
    if (moves.some(m => isPlane(m.t))) { D.planeOpp++; if (isPlane(mv.t)) D.planeChosen++; }
    if (!ctx.last && ctx.counts[ctx.landlord] === 1 && moves.some(m => m.t !== T.SINGLE)) {
      D.leadL1Choice++; if (mv.t === T.SINGLE) D.leadSingleAvoidableL1++;
    }
    if (ctx.last && isBomb(ctx.last.t) && ctx.lastPlayer === ctx.landlord && moves.some(m => isBomb(m.t))) {
      D.counterOpp++; if (isBomb(mv.t)) D.counterChosen++;
    }
    return res;
  };
  const choosers = [landlordChooser, wrap(farmerChoosers[0]), wrap(farmerChoosers[1])];
  for (let g = 0; g < games; g++) { const res = playGame(0, choosers, false); if (res.winner !== 0) D.farmerWins++; }
  const r3 = x => +x.toFixed(3);
  return {
    farmerWinRate: r3(D.farmerWins / games),
    planeChooseRate: D.planeOpp ? r3(D.planeChosen / D.planeOpp) : null, planeOpp: D.planeOpp,
    counterRate: D.counterOpp ? r3(D.counterChosen / D.counterOpp) : null, counterOpp: D.counterOpp,
    avoidableSingleLeadRateL1: D.leadL1Choice ? r3(D.leadSingleAvoidableL1 / D.leadL1Choice) : null, leadL1Choice: D.leadL1Choice
  };
}

function runEval() {
  const G = EVAL_GAMES;
  const ev = { games: stats.games };
  if (PHASE === 'exploiter') {
    ev.exploiterVsChampFarmers = +evalMatch(greedyChooser(models.landlord), [greedyChooser(champFarmerA), greedyChooser(champFarmerB)], G).toFixed(3);
  } else {
    ev.selfLandlordWinRate = +evalMatch(greedyChooser(models.landlord), [greedyChooser(models.farmerA), greedyChooser(models.farmerB)], G).toFixed(3);
    ev.champLandlordVsNewFarmers = +evalMatch(greedyChooser(champLandlord), [greedyChooser(models.farmerA), greedyChooser(models.farmerB)], G).toFixed(3);
    if (exploiter) ev.exploiterVsNewFarmers = +evalMatch(greedyChooser(exploiter), [greedyChooser(models.farmerA), greedyChooser(models.farmerB)], G).toFixed(3);
    ev.diagVsChamp = diagStats(greedyChooser(champLandlord), [greedyChooser(models.farmerA), greedyChooser(models.farmerB)], G);
  }
  stats.evalHistory.push(ev);
  console.log('[eval] ' + JSON.stringify(ev));
  return ev;
}

function statusJson() {
  const elapsed = (Date.now() - stats.startTime) / 1000;
  return {
    phase: PHASE, acId: AC_ID, port: PORT, games: stats.games, targetGames: TARGET_GAMES,
    done: stats.done, warmStarted: stats.warmStarted, exploiterLoaded: !!exploiter,
    lrP: +models.farmerA.lrP.toFixed(6), bufferA: models.farmerA.buffer.length, bufferB: models.farmerB.buffer.length,
    gamesPerSec: +(stats.games / Math.max(elapsed, 1)).toFixed(2), elapsedSec: Math.round(elapsed),
    lastEval: stats.evalHistory.length ? stats.evalHistory[stats.evalHistory.length - 1] : null
  };
}

// ---- v7 final diag (derived from ac7.js, training loop removed) ----
const DIAG_GAMES = parseInt(process.env.DIAG_GAMES || '4000', 10);
loadChamp();
const groups = [];
for (const id of [1, 2, 3, 4]) {
  const data = JSON.parse(fs.readFileSync(path.join(__dirname, `v7-${id}-ckpt.json`), 'utf8'));
  for (const name of Object.keys(models)) loadAC(models[name], data.models[name]);
  const t0 = Date.now();
  const diag = diagStats(greedyChooser(champLandlord), [greedyChooser(models.farmerA), greedyChooser(models.farmerB)], DIAG_GAMES);
  const row = { group: id, ckptGames: data.games, diagGames: DIAG_GAMES, diag, sec: +((Date.now()-t0)/1000).toFixed(1) };
  groups.push(row);
  console.log('[diag] ' + JSON.stringify(row));
}
const best = groups.reduce((a, b) => b.diag.farmerWinRate > a.diag.farmerWinRate ? b : a);
const bestData = JSON.parse(fs.readFileSync(path.join(__dirname, `v7-${best.group}-ckpt.json`), 'utf8'));
for (const name of Object.keys(models)) loadAC(models[name], bestData.models[name]);
const t0 = Date.now();
const internal = +evalMatch(greedyChooser(models.landlord), [greedyChooser(models.farmerA), greedyChooser(models.farmerB)], DIAG_GAMES).toFixed(4);
const result = { diagGames: DIAG_GAMES, groups, bestGroup: best.group, bestInternalLandlordWinRate: internal, internalGames: DIAG_GAMES, internalSec: +((Date.now()-t0)/1000).toFixed(1), championLandlord: 'v4-2-ckpt.json', championFarmers: 'v4-4-ckpt.json', finishedAt: new Date().toISOString() };
fs.writeFileSync(path.join(__dirname, 'diag-v7-result.json'), JSON.stringify(result, null, 1));
console.log('[result] ' + JSON.stringify(result));
