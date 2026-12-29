'use strict';
// Dou Dizhu PIMC (perfect-information Monte Carlo) inference search on top of
// the finalized champion trio (landlord v4-2L + farmers v4-4F + hard rule).
// Champion weights are NOT modified. Policy/feature code mirrors ac7.js
// (98-dim state features; champion 84-dim weights prefix-copied, rows 84..97
// zeroed, so the policy function equals champion+rule exactly).
//
// Search design:
//  - Candidates: top-K by champion policy score (after hard-rule filter),
//    plus pass / bomb / rocket whenever legal (even if outside top-K).
//  - Determinization: unseen = full deck - own hand - played cards,
//    randomly split between the other two seats by their remaining counts.
//    The search function only receives visible information (own hand, counts,
//    public play history, table card); hidden hands are never passed in.
//    Bottom cards stay in the unseen pool for a farmer searcher.
//  - Rollout: all three seats play champion policy + hard rule to the end;
//    searcher's first move is forced to the candidate. Common
//    determinizations are shared across candidates (paired comparison).
//  - Adaptive budget: more determinizations in the endgame (rollouts are
//    shorter there); skip search when the policy margin is overwhelming.
// Pure JS, no deps. Requires ./league.js (T, genMoves).
const fs = require('fs');
const path = require('path');
const L = require('./league.js');
const T = L.T;

const CHAMP_L_CKPT = process.env.CHAMP_L_CKPT ? path.resolve(process.env.CHAMP_L_CKPT) : path.join(__dirname, '..', 'weights', 'v4-2-ckpt.json');
const CHAMP_F_CKPT = process.env.CHAMP_F_CKPT ? path.resolve(process.env.CHAMP_F_CKPT) : path.join(__dirname, '..', 'weights', 'v4-4-ckpt.json');
const MODE = process.env.MODE || 'smoke'; // bench | smoke | eval-farmers | eval-landlord
const GAMES = parseInt(process.env.GAMES || '50', 10);
const SEED = parseInt(process.env.SEED || '1', 10);
const K = parseInt(process.env.K || '8', 10);
const DETS = parseInt(process.env.DETS || '16', 10); // determinizations per candidate (base)
const ROLLOUT_TEMP = parseFloat(process.env.ROLLOUT_TEMP || '0'); // 0 = greedy rollout
const MARGIN_SKIP = parseFloat(process.env.MARGIN_SKIP || '3.0'); // skip search if top1-top2 score gap exceeds this
const OUT = process.env.OUT ? path.resolve(process.env.OUT) : null;

const IN_S = 98, IN_C = 30, H = 128;

// Seeded RNG (mulberry32) for reproducible shards.
let rngState = SEED >>> 0;
function rng() {
  rngState |= 0; rngState = (rngState + 0x6D2B79F5) | 0;
  let t = Math.imul(rngState ^ (rngState >>> 15), 1 | rngState);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}
function handCount(c) { let n = 0; for (let r = 3; r <= 17; r++) n += c[r]; return n; }

// ---------- Champion policy (from ac7.js, policy net only) ----------
function makePolicy() {
  const P = {};
  P.W1s = new Float32Array(IN_S * H); P.W1c = new Float32Array(IN_C * H);
  P.b1 = new Float32Array(H); P.W2 = new Float32Array(H * H); P.b2 = new Float32Array(H);
  P.W3 = new Float32Array(H); P.b3 = new Float32Array(1);
  return { P };
}
function loadPolicy(ac, d) {
  if (!d || !d.P) return;
  for (const k in ac.P) if (d.P[k]) ac.P[k].set(d.P[k]);
  for (let r = 84; r < IN_S; r++) for (let j = 0; j < H; j++) ac.P.W1s[r * H + j] = 0;
}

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
  const pb = ctx.playedBy, bb = ctx.bombsBy, psb = ctx.passBy;
  if (pb) {
    const nxt = (seat + 1) % 3, prv = (seat + 2) % 3;
    const high = s => pb[s][14] + pb[s][15] + pb[s][16] + pb[s][17];
    const ctrl = s => pb[s][15] + pb[s][16] + pb[s][17];
    xs[86] = high(nxt) / 8;
    xs[87] = high(prv) / 8;
    xs[88] = Math.min(bb[nxt], 3) / 3;
    xs[89] = Math.min(bb[prv], 3) / 3;
    xs[90] = partner >= 0 ? high(partner) / 8 : 0;
    xs[91] = (isL ? (high((landlord + 1) % 3) + high((landlord + 2) % 3)) / 16 : high(landlord) / 8);
    xs[92] = Math.min(psb[nxt], 10) / 10;
    xs[93] = Math.min(psb[prv], 10) / 10;
    xs[94] = partner >= 0 ? Math.min(psb[partner], 10) / 10 : 0;
    xs[95] = ctrl(nxt) / 6;
    xs[96] = ctrl(prv) / 6;
    xs[97] = Math.min(isL ? bb[(landlord + 1) % 3] + bb[(landlord + 2) % 3] : bb[landlord], 3) / 3;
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
  return [[mv.t, 1], [15, mv.rank / 17], [16, mv.len / 12], [17, mv.n / 20],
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
}

// Reused buffers for forward pass (single-threaded).
const _pre = new Float32Array(H);
const _h1 = new Float32Array(H);
const _h2 = new Float32Array(H);
function policyScores(ac, xs, candsFeats) {
  const P = ac.P, n = candsFeats.length;
  const scores = new Float32Array(n);
  for (let j = 0; j < H; j++) {
    let s = P.b1[j];
    for (let i = 0; i < IN_S; i++) if (xs[i]) s += xs[i] * P.W1s[i * H + j];
    _pre[j] = s;
  }
  for (let ci = 0; ci < n; ci++) {
    for (let j = 0; j < H; j++) {
      let s = _pre[j];
      const feats = candsFeats[ci];
      for (let f = 0; f < feats.length; f++) { const fv = feats[f][1]; if (fv) s += fv * P.W1c[feats[f][0] * H + j]; }
      _h1[j] = Math.tanh(s);
    }
    for (let j = 0; j < H; j++) {
      let s = P.b2[j];
      for (let i = 0; i < H; i++) s += _h1[i] * P.W2[i * H + j];
      _h2[j] = Math.tanh(s);
    }
    let sc = P.b3[0];
    for (let i = 0; i < H; i++) sc += _h2[i] * P.W3[i];
    scores[ci] = sc;
  }
  return scores;
}

// Hard rule filter: returns indices into moves allowed for selection.
function ruleKeep(ctx, moves) {
  if (!ctx.last) {
    const oppMin = ctx.seat === ctx.landlord
      ? Math.min(ctx.counts[(ctx.landlord + 1) % 3], ctx.counts[(ctx.landlord + 2) % 3])
      : ctx.counts[ctx.landlord];
    if (oppMin === 1) {
      const k = [];
      moves.forEach((m, i) => { if (m.t !== T.SINGLE) k.push(i); });
      if (k.length && k.length < moves.length) return k;
    }
  }
  return moves.map((_, i) => i);
}

// Score legal moves with champion policy (after rule filter).
// Returns {keep, scores} where scores align with keep.
function scoreMoves(ac, ctx, moves) {
  const keep = ruleKeep(ctx, moves);
  const sf = stateFeatures(ctx);
  const feats = keep.map(i => candFeatures(moves[i], ctx, sf));
  const scores = policyScores(ac, sf.xs, feats);
  return { keep, scores, xs: sf.xs, feats };
}

function pickByScores(scores, temp) {
  if (!temp || temp <= 0) {
    let best = 0;
    for (let i = 1; i < scores.length; i++) if (scores[i] > scores[best]) best = i;
    return best;
  }
  let mx = -Infinity;
  for (let i = 0; i < scores.length; i++) if (scores[i] > mx) mx = scores[i];
  let sum = 0;
  const w = new Float64Array(scores.length);
  for (let i = 0; i < scores.length; i++) { w[i] = Math.exp((scores[i] - mx) / temp); sum += w[i]; }
  let r = rng() * sum;
  for (let i = 0; i < w.length; i++) { r -= w[i]; if (r <= 0) return i; }
  return w.length - 1;
}

// ---------- Game state / rollout ----------
const champ = { landlord: makePolicy(), farmerA: makePolicy(), farmerB: makePolicy() };
function loadChamp() {
  const seedL = JSON.parse(fs.readFileSync(CHAMP_L_CKPT, 'utf8'));
  const seedF = JSON.parse(fs.readFileSync(CHAMP_F_CKPT, 'utf8'));
  loadPolicy(champ.landlord, seedL.models.landlord);
  loadPolicy(champ.farmerA, seedF.models.farmerA);
  loadPolicy(champ.farmerB, seedF.models.farmerB);
}
let POLICIES = null;
const seatPolicy = () => POLICIES || [champ.landlord, champ.farmerA, champ.farmerB];

function dealSeeded() {
  const deck = [];
  for (let r = 3; r <= 15; r++) for (let k = 0; k < 4; k++) deck.push(r);
  deck.push(16, 17);
  for (let i = deck.length - 1; i > 0; i--) { const j = (rng() * (i + 1)) | 0; const tmp = deck[i]; deck[i] = deck[j]; deck[j] = tmp; }
  const hands = [new Int8Array(18), new Int8Array(18), new Int8Array(18)];
  for (let i = 0; i < 51; i++) hands[i % 3][deck[i]]++;
  for (let i = 51; i < 54; i++) hands[0][deck[i]]++; // landlord seat 0 takes bottom
  return hands;
}

function newState(hands) {
  return {
    hands, landlord: 0, cur: 0, last: null, lastPlayer: -1, passStreak: 0,
    played: new Int8Array(18),
    playedBy: [new Int8Array(18), new Int8Array(18), new Int8Array(18)],
    bombsBy: [0, 0, 0], passBy: [0, 0, 0], bombsPlayed: 0,
    prevTrickWinner: -1, turns: 0
  };
}
function cloneState(st) {
  return {
    hands: st.hands.map(h => Int8Array.from(h)), landlord: st.landlord, cur: st.cur,
    last: st.last, lastPlayer: st.lastPlayer, passStreak: st.passStreak,
    played: Int8Array.from(st.played),
    playedBy: st.playedBy.map(h => Int8Array.from(h)),
    bombsBy: st.bombsBy.slice(), passBy: st.passBy.slice(),
    bombsPlayed: st.bombsPlayed, prevTrickWinner: st.prevTrickWinner, turns: st.turns
  };
}
function ctxOf(st, seat) {
  return {
    hand: st.hands[seat], seat, landlord: st.landlord,
    counts: [handCount(st.hands[0]), handCount(st.hands[1]), handCount(st.hands[2])],
    last: st.last, lastPlayer: st.lastPlayer, played: st.played,
    bombsPlayed: st.bombsPlayed, turns: st.turns, prevTrickWinner: st.prevTrickWinner,
    playedBy: st.playedBy, bombsBy: st.bombsBy, passBy: st.passBy
  };
}
// Apply move mv by st.cur; returns winner seat or -1.
function applyMove(st, mv) {
  const cur = st.cur;
  st.turns++;
  if (mv.t === T.PASS) {
    st.passBy[cur]++;
    st.passStreak++;
    if (st.passStreak >= 2) {
      st.prevTrickWinner = st.lastPlayer;
      st.last = null; st.cur = st.lastPlayer; st.passStreak = 0;
      return -1;
    }
  } else {
    const hand = st.hands[cur];
    for (const [r, k] of mv.use) { hand[r] -= k; st.played[r] += k; st.playedBy[cur][r] += k; }
    if (mv.t === T.BOMB || mv.t === T.ROCKET) { st.bombsPlayed++; st.bombsBy[cur]++; }
    if (handCount(hand) === 0) return cur;
    st.last = mv; st.lastPlayer = cur; st.passStreak = 0;
  }
  st.cur = (cur + 1) % 3;
  return -1;
}
// Rollout to terminal with champion policy (+rule) for all seats.
function rollout(st) {
  const pols = seatPolicy();
  let guard = 0;
  while (guard++ < 600) {
    const seat = st.cur;
    const moves = L.genMoves(st.hands[seat], st.last);
    const { keep, scores } = scoreMoves(pols[seat], ctxOf(st, seat), moves);
    const mv = moves[keep[pickByScores(scores, ROLLOUT_TEMP)]];
    const w = applyMove(st, mv);
    if (w >= 0) return w;
  }
  return st.landlord;
}

// ---------- PIMC search ----------
// visible: ONLY information the searcher may see. No hidden hands.
// {seat, landlord, hand, counts, played, playedBy, bombsBy, passBy,
//  bombsPlayed, last, lastPlayer, passStreak, prevTrickWinner, turns}
const searchStats = { decisions: 0, searched: 0, skippedMargin: 0, forced: 0, totalMs: 0, rollouts: 0, candTotal: 0 };

function determinize(visible) {
  const unseen = [];
  for (let r = 3; r <= 17; r++) {
    const total = r <= 15 ? 4 : 1;
    const n = total - visible.hand[r] - visible.played[r];
    for (let i = 0; i < n; i++) unseen.push(r);
  }
  for (let i = unseen.length - 1; i > 0; i--) { const j = (rng() * (i + 1)) | 0; const tmp = unseen[i]; unseen[i] = unseen[j]; unseen[j] = tmp; }
  const hands = [new Int8Array(18), new Int8Array(18), new Int8Array(18)];
  hands[visible.seat] = Int8Array.from(visible.hand);
  const others = [0, 1, 2].filter(s => s !== visible.seat);
  let idx = 0;
  for (const s of others) {
    for (let i = 0; i < visible.counts[s]; i++) hands[s][unseen[idx++]]++;
  }
  return hands;
}

let RETURN_INFO = false;
function searchChoose(visible, moves) {
  const t0 = Date.now();
  searchStats.decisions++;
  const pols = seatPolicy();
  const ctx = {
    hand: visible.hand, seat: visible.seat, landlord: visible.landlord, counts: visible.counts,
    last: visible.last, lastPlayer: visible.lastPlayer, played: visible.played,
    bombsPlayed: visible.bombsPlayed, turns: visible.turns, prevTrickWinner: visible.prevTrickWinner,
    playedBy: visible.playedBy, bombsBy: visible.bombsBy, passBy: visible.passBy
  };
  const { keep, scores, xs, feats } = scoreMoves(pols[visible.seat], ctx, moves);
  const order = keep.map((mi, i) => ({ mi, s: scores[i] })).sort((a, b) => b.s - a.s);
  if (order.length === 1) { searchStats.forced++; searchStats.totalMs += Date.now() - t0; return RETURN_INFO ? { idx: order[0].mi, keep, xs, feats, searched: false, winByKeep: null } : order[0].mi; }
  if (order[0].s - order[1].s > MARGIN_SKIP) {
    searchStats.skippedMargin++;
    searchStats.totalMs += Date.now() - t0;
    return RETURN_INFO ? { idx: order[0].mi, keep, xs, feats, searched: false, winByKeep: null } : order[0].mi;
  }
  // Candidate set: top-K + forced pass/bomb/rocket.
  const candSet = new Set(order.slice(0, K).map(o => o.mi));
  for (const mi of keep) {
    const t = moves[mi].t;
    if (t === T.PASS || t === T.BOMB || t === T.ROCKET) candSet.add(mi);
  }
  const cands = [...candSet];
  const totalCards = visible.counts[0] + visible.counts[1] + visible.counts[2];
  let dets = DETS;
  if (totalCards <= 12) dets = DETS * 2;
  if (totalCards <= 7) dets = DETS * 4;
  const wins = new Float64Array(cands.length);
  const searcherIsLandlord = visible.seat === visible.landlord;
  for (let d = 0; d < dets; d++) {
    const hands = determinize(visible);
    const base = {
      hands, landlord: visible.landlord, cur: visible.seat, last: visible.last,
      lastPlayer: visible.lastPlayer, passStreak: visible.passStreak,
      played: visible.played, playedBy: visible.playedBy, bombsBy: visible.bombsBy,
      passBy: visible.passBy, bombsPlayed: visible.bombsPlayed,
      prevTrickWinner: visible.prevTrickWinner, turns: visible.turns
    };
    for (let ci = 0; ci < cands.length; ci++) {
      const st = cloneState(base);
      const w0 = applyMove(st, moves[cands[ci]]);
      const winner = w0 >= 0 ? w0 : rollout(st);
      const searcherWon = searcherIsLandlord ? winner === visible.landlord : winner !== visible.landlord;
      if (searcherWon) wins[ci]++;
      searchStats.rollouts++;
    }
  }
  let best = 0;
  for (let i = 1; i < cands.length; i++) if (wins[i] > wins[best]) best = i;
  searchStats.searched++;
  searchStats.candTotal += cands.length;
  searchStats.totalMs += Date.now() - t0;
  if (RETURN_INFO) {
    const winByKeep = new Float32Array(keep.length).fill(-1);
    cands.forEach((mi, ci) => { winByKeep[keep.indexOf(mi)] = wins[ci] / dets; });
    return { idx: cands[best], keep, xs, feats, searched: true, winByKeep };
  }
  return cands[best];
}

function visibleOf(st, seat) {
  return {
    seat, landlord: st.landlord, hand: Int8Array.from(st.hands[seat]),
    counts: [handCount(st.hands[0]), handCount(st.hands[1]), handCount(st.hands[2])],
    played: Int8Array.from(st.played),
    playedBy: st.playedBy.map(h => Int8Array.from(h)),
    bombsBy: st.bombsBy.slice(), passBy: st.passBy.slice(),
    bombsPlayed: st.bombsPlayed, last: st.last, lastPlayer: st.lastPlayer,
    passStreak: st.passStreak, prevTrickWinner: st.prevTrickWinner, turns: st.turns
  };
}

// ---------- Eval harness ----------
// searchSeats: set of seats using PIMC; others champion greedy.
function playEvalGame(searchSeats) {
  const st = newState(dealSeeded());
  const pols = seatPolicy();
  let guard = 0;
  while (guard++ < 600) {
    const seat = st.cur;
    const moves = L.genMoves(st.hands[seat], st.last);
    let mv;
    if (searchSeats.has(seat)) {
      mv = moves[searchChoose(visibleOf(st, seat), moves)];
    } else {
      const { keep, scores } = scoreMoves(pols[seat], ctxOf(st, seat), moves);
      mv = moves[keep[pickByScores(scores, 0)]];
    }
    const w = applyMove(st, mv);
    if (w >= 0) return w;
  }
  return st.landlord;
}

function runEval(searchSeats, games, label) {
  const t0 = Date.now();
  let landlordWins = 0;
  for (let g = 0; g < games; g++) {
    if (playEvalGame(searchSeats) === 0) landlordWins++;
    if ((g + 1) % 50 === 0) console.log(`[${label}] ${g + 1}/${games} landlordWinRate=${(landlordWins / (g + 1)).toFixed(3)} elapsed=${((Date.now() - t0) / 1000).toFixed(0)}s`);
  }
  const sec = (Date.now() - t0) / 1000;
  const result = {
    label, games, seed: SEED, K, detsBase: DETS, rolloutTemp: ROLLOUT_TEMP, marginSkip: MARGIN_SKIP,
    landlordWins, landlordWinRate: +(landlordWins / games).toFixed(4),
    farmerWinRate: +(1 - landlordWins / games).toFixed(4),
    sec: +sec.toFixed(1), secPerGame: +(sec / games).toFixed(2),
    search: {
      decisions: searchStats.decisions, searched: searchStats.searched,
      skippedMargin: searchStats.skippedMargin, forced: searchStats.forced,
      rollouts: searchStats.rollouts,
      avgCand: searchStats.searched ? +(searchStats.candTotal / searchStats.searched).toFixed(2) : 0,
      avgStepMsAll: searchStats.decisions ? +(searchStats.totalMs / searchStats.decisions).toFixed(1) : 0,
      avgStepMsSearched: searchStats.searched ? +(searchStats.totalMs / searchStats.searched).toFixed(1) : 0
    },
    finishedAt: new Date().toISOString()
  };
  console.log('[result] ' + JSON.stringify(result));
  if (OUT) fs.writeFileSync(OUT, JSON.stringify(result, null, 1));
  return result;
}

function bench() {
  // Time full-game greedy rollouts from fresh deals.
  const N = 200;
  const t0 = Date.now();
  let landlordWins = 0;
  for (let g = 0; g < N; g++) {
    const st = newState(dealSeeded());
    if (rollout(st) === 0) landlordWins++;
  }
  const ms = Date.now() - t0;
  console.log(JSON.stringify({
    benchRolloutGames: N, msPerRolloutGame: +(ms / N).toFixed(2),
    landlordWinRateGreedySelfPlay: +(landlordWins / N).toFixed(3), rolloutTemp: ROLLOUT_TEMP
  }));
}

loadChamp();

// ================= Distillation + value leaf (routes 4 & 5) =================
// Modes: gen | train-policy | train-value | eval
// Env: ROLE=farmer|landlord, DATA=file1,file2, CKPT_IN, CKPT_OUT, EPOCHS, LR,
//      EVAL_KIND=distF-policy|distF-search|distL-policy|leaf|leaf128, DIST_F, DIST_L, VALUE_CKPT
function loadPolicyFull(ac, d) { // no row zeroing (distilled nets use rows 84..97)
  if (!d || !d.P) return;
  for (const k in ac.P) if (d.P[k]) ac.P[k].set(d.P[k]);
}
function dumpPolicy(ac) {
  const P = {};
  for (const k in ac.P) P[k] = Array.from(ac.P[k]);
  return { P };
}
function makeValue() {
  const V = {};
  V.W1 = new Float32Array(IN_S * H); V.b1 = new Float32Array(H);
  V.W2 = new Float32Array(H * H); V.b2 = new Float32Array(H);
  V.W3 = new Float32Array(H); V.b3 = new Float32Array(1);
  return { V };
}
function loadValueInit(vn, d) { // champion V: W1 is 84*H prefix
  if (!d || !d.V) return;
  const src = d.V;
  if (src.W1) vn.V.W1.set(src.W1); // prefix rows align (84*H), rest stays 0
  for (const k of ['b1', 'W2', 'b2', 'W3', 'b3']) if (src[k]) vn.V[k].set(src[k]);
}
const _vh1 = new Float32Array(H), _vh2 = new Float32Array(H);
function valueForward(vn, xs, cache) {
  const V = vn.V;
  for (let j = 0; j < H; j++) {
    let s = V.b1[j];
    for (let i = 0; i < IN_S; i++) if (xs[i]) s += xs[i] * V.W1[i * H + j];
    _vh1[j] = Math.tanh(s);
  }
  for (let j = 0; j < H; j++) {
    let s = V.b2[j];
    for (let i = 0; i < H; i++) s += _vh1[i] * V.W2[i * H + j];
    _vh2[j] = Math.tanh(s);
  }
  let logit = V.b3[0];
  for (let i = 0; i < H; i++) logit += _vh2[i] * V.W3[i];
  if (cache) { cache.h1.set(_vh1); cache.h2.set(_vh2); }
  return 1 / (1 + Math.exp(-logit));
}

// ---------- Data generation: all-seat search self-play ----------
// Record: 8B header [seat,ncand,chosenKeep,searched,outcome,0,0,0], xs 98 i8,
// per cand 33B [win255, 16*(featIdx u8, featVal i8)]. win255=255 unknown.
function q8(v) { const x = Math.round(v * 127); return x > 127 ? 127 : x < -127 ? -127 : x; }
function genData() {
  const out = process.env.OUT;
  const games = GAMES;
  RETURN_INFO = true;
  if (process.env.BASE_F || process.env.BASE_L) {
    // Round-2+: self-play search on distilled base policies (full rows, no zeroing)
    const baseL = makePolicy(), baseF = makePolicy();
    if (process.env.BASE_L) loadPolicyFull(baseL, JSON.parse(fs.readFileSync(process.env.BASE_L, 'utf8')));
    else loadPolicyFull(baseL, dumpPolicy(champ.landlord));
    if (process.env.BASE_F) loadPolicyFull(baseF, JSON.parse(fs.readFileSync(process.env.BASE_F, 'utf8')));
    else loadPolicyFull(baseF, dumpPolicy(champ.farmerA));
    POLICIES = [baseL, baseF, baseF];
    console.log('[gen] distilled base: L=' + (process.env.BASE_L || 'champion') + ' F=' + (process.env.BASE_F || 'champion'));
  }
  const fd = fs.openSync(out, 'w');
  let decisions = 0, searched = 0, landlordWins = 0;
  const t0 = Date.now();
  for (let g = 0; g < games; g++) {
    const st = newState(dealSeeded());
    const chunks = [];
    let winner = -1, guard = 0;
    while (guard++ < 600) {
      const seat = st.cur;
      const moves = L.genMoves(st.hands[seat], st.last);
      const info = searchChoose(visibleOf(st, seat), moves);
      const nc = info.keep.length;
      const buf = Buffer.alloc(8 + IN_S + nc * 33);
      buf[0] = seat; buf[1] = nc; buf[2] = info.keep.indexOf(info.idx);
      buf[3] = info.searched ? 1 : 0;
      for (let i = 0; i < IN_S; i++) buf.writeInt8(q8(info.xs[i]), 8 + i);
      for (let c = 0; c < nc; c++) {
        const base = 8 + IN_S + c * 33;
        buf[base] = info.searched && info.winByKeep[c] >= 0 ? Math.round(info.winByKeep[c] * 254) : 255;
        const feats = info.feats[c];
        for (let f = 0; f < 16; f++) {
          buf[base + 1 + f * 2] = feats[f][0];
          buf.writeInt8(q8(feats[f][1]), base + 2 + f * 2);
        }
      }
      chunks.push(buf);
      decisions++; if (info.searched) searched++;
      const w = applyMove(st, moves[info.idx]);
      if (w >= 0) { winner = w; break; }
    }
    if (winner === 0) landlordWins++;
    for (const buf of chunks) {
      const seat = buf[0];
      buf[4] = (seat === 0) === (winner === 0) ? 1 : 0; // seat camp won
      fs.writeSync(fd, buf);
    }
    if ((g + 1) % 200 === 0) console.log(`[gen] ${g + 1}/${games} dec=${decisions} searched=${searched} landlordWin=${(landlordWins / (g + 1)).toFixed(3)} elapsed=${((Date.now() - t0) / 1000).toFixed(0)}s`);
  }
  fs.closeSync(fd);
  const sec = (Date.now() - t0) / 1000;
  console.log('[gen-result] ' + JSON.stringify({ games, decisions, searched, landlordWinRate: +(landlordWins / games).toFixed(4), sec: +sec.toFixed(1), secPerGame: +(sec / games).toFixed(3), dets: DETS, seed: SEED }));
}

// ---------- Dataset access ----------
function loadDataset(files) {
  const bufs = files.map(f => fs.readFileSync(f));
  const offsets = []; // [bufIdx, offset]
  bufs.forEach((buf, bi) => {
    let off = 0;
    while (off < buf.length) {
      offsets.push(bi, off);
      off += 8 + IN_S + buf[off + 1] * 33;
    }
  });
  return { bufs, offsets, n: offsets.length / 2 };
}
const _xs = new Float32Array(IN_S);
function readRecord(ds, recIdx, rec) {
  const buf = ds.bufs[ds.offsets[recIdx * 2]];
  const off = ds.offsets[recIdx * 2 + 1];
  rec.seat = buf[off]; rec.nc = buf[off + 1]; rec.chosen = buf[off + 2];
  rec.searched = buf[off + 3]; rec.outcome = buf[off + 4];
  for (let i = 0; i < IN_S; i++) _xs[i] = buf.readInt8(off + 8 + i) / 127;
  rec.xs = _xs;
  rec.win = rec.win || new Float32Array(192);
  rec.feats = rec.feats || [];
  for (let c = 0; c < rec.nc; c++) {
    const base = off + 8 + IN_S + c * 33;
    rec.win[c] = buf[base] === 255 ? -1 : buf[base] / 254;
    if (!rec.feats[c]) rec.feats[c] = [];
    const fl = rec.feats[c];
    fl.length = 0;
    for (let f = 0; f < 16; f++) fl.push([buf[base + 1 + f * 2], buf.readInt8(base + 2 + f * 2) / 127]);
  }
  return rec;
}

// ---------- Adam ----------
function makeAdam(params) {
  return { m: params.map(p => new Float32Array(p.length)), v: params.map(p => new Float32Array(p.length)), t: 0 };
}
function adamStep(params, grads, opt, lr) {
  opt.t++;
  const b1 = 0.9, b2 = 0.999, eps = 1e-8;
  const bc1 = 1 - Math.pow(b1, opt.t), bc2 = 1 - Math.pow(b2, opt.t);
  for (let pi = 0; pi < params.length; pi++) {
    const p = params[pi], g = grads[pi], m = opt.m[pi], v = opt.v[pi];
    for (let i = 0; i < p.length; i++) {
      const gi = g[i];
      m[i] = b1 * m[i] + (1 - b1) * gi;
      v[i] = b2 * v[i] + (1 - b2) * gi * gi;
      p[i] -= lr * (m[i] / bc1) / (Math.sqrt(v[i] / bc2) + eps);
      g[i] = 0;
    }
  }
}

// ---------- Policy distillation training ----------
// Soft target: softmax(winrate / TAU) over searched cands (unsearched target 0,
// still in denominator). Non-searched decisions: hard target, weight 0.3, subsampled.
function trainPolicy() {
  const role = process.env.ROLE || 'farmer';
  const files = (process.env.DATA || '').split(',');
  const epochs = parseInt(process.env.EPOCHS || '3', 10);
  const lr0 = parseFloat(process.env.LR || '0.0002');
  const TAU = parseFloat(process.env.TAU || '0.08');
  const ds = loadDataset(files);
  const ac = makePolicy();
  if (process.env.CKPT_IN) {
    // Round-2+: hot-start from previous distilled checkpoint (full rows)
    loadPolicyFull(ac, JSON.parse(fs.readFileSync(process.env.CKPT_IN, 'utf8')));
    console.log('[train-policy] hot-start CKPT_IN=' + process.env.CKPT_IN);
  } else {
    const seedFile = role === 'landlord' ? CHAMP_L_CKPT : CHAMP_F_CKPT;
    const seed = JSON.parse(fs.readFileSync(seedFile, 'utf8'));
    loadPolicy(ac, role === 'landlord' ? seed.models.landlord : role === 'farmerB' ? seed.models.farmerB : seed.models.farmerA);
  }
  const P = ac.P;
  const params = [P.W1s, P.W1c, P.b1, P.W2, P.b2, P.W3, P.b3];
  const grads = params.map(p => new Float32Array(p.length));
  const [gW1s, gW1c, gb1, gW2, gb2, gW3, gb3] = grads;
  const opt = makeAdam(params);
  const p0 = params.map(p => Float32Array.from(p));
  const ANCHOR = parseFloat(process.env.ANCHOR || '0');
  // index split: val = every 20th record of this role
  const rec = {};
  const trainIdx = [], valIdx = [];
  for (let i = 0; i < ds.n; i++) {
    const buf = ds.bufs[ds.offsets[i * 2]], off = ds.offsets[i * 2 + 1];
    const seat = buf[off], searched = buf[off + 3];
    const isRole = role === 'landlord' ? seat === 0 : role === 'farmerA' ? seat === 1 : role === 'farmerB' ? seat === 2 : seat !== 0;
    if (!isRole) continue;
    if (i % 20 === 0) { if (searched) valIdx.push(i); continue; }
    if (!searched && rng() > 0.25) continue; // subsample easy decisions
    trainIdx.push(i);
  }
  console.log(`[train-policy ${role}] dataset=${ds.n} train=${trainIdx.length} valSearched=${valIdx.length}`);
  const MAXC = 192;
  const h1s = new Float32Array(MAXC * H), h2s = new Float32Array(MAXC * H);
  const pre = new Float32Array(H), dpre = new Float32Array(H);
  const scores = new Float32Array(MAXC), probs = new Float32Array(MAXC), target = new Float32Array(MAXC);
  const dh1pre = new Float32Array(H), dh2pre = new Float32Array(H);
  function forward(xs, feats, nc) {
    for (let j = 0; j < H; j++) {
      let s = P.b1[j];
      for (let i = 0; i < IN_S; i++) if (xs[i]) s += xs[i] * P.W1s[i * H + j];
      pre[j] = s;
    }
    for (let c = 0; c < nc; c++) {
      const h1 = h1s.subarray(c * H, c * H + H), h2 = h2s.subarray(c * H, c * H + H);
      for (let j = 0; j < H; j++) {
        let s = pre[j];
        const fl = feats[c];
        for (let f = 0; f < fl.length; f++) if (fl[f][1]) s += fl[f][1] * P.W1c[fl[f][0] * H + j];
        h1[j] = Math.tanh(s);
      }
      for (let j = 0; j < H; j++) {
        let s = P.b2[j];
        for (let i = 0; i < H; i++) s += h1[i] * P.W2[i * H + j];
        h2[j] = Math.tanh(s);
      }
      let sc = P.b3[0];
      for (let i = 0; i < H; i++) sc += h2[i] * P.W3[i];
      scores[c] = sc;
    }
  }
  function valAccuracy() {
    let correct = 0;
    for (const i of valIdx) {
      readRecord(ds, i, rec);
      forward(rec.xs, rec.feats, rec.nc);
      let best = 0;
      for (let c = 1; c < rec.nc; c++) if (scores[c] > scores[best]) best = c;
      if (best === rec.chosen) correct++;
    }
    return valIdx.length ? correct / valIdx.length : 0;
  }
  const acc0 = valAccuracy();
  console.log(`[train-policy ${role}] val imitation acc before=${acc0.toFixed(4)}`);
  const BATCH = 32;
  for (let ep = 0; ep < epochs; ep++) {
    const lr = lr0 * Math.pow(0.5, ep);
    // shuffle
    for (let i = trainIdx.length - 1; i > 0; i--) { const j = (rng() * (i + 1)) | 0; const t = trainIdx[i]; trainIdx[i] = trainIdx[j]; trainIdx[j] = t; }
    let lossSum = 0, seen = 0, inBatch = 0;
    const t0 = Date.now();
    for (const i of trainIdx) {
      readRecord(ds, i, rec);
      const nc = rec.nc;
      forward(rec.xs, rec.feats, nc);
      // target
      let tsum = 0;
      if (rec.searched && process.env.MINMARGIN) {
        let m1 = -1, m2 = -1;
        for (let c = 0; c < nc; c++) { if (rec.win[c] > m1) { m2 = m1; m1 = rec.win[c]; } else if (rec.win[c] > m2) m2 = rec.win[c]; }
        if (m1 - m2 < parseFloat(process.env.MINMARGIN)) continue;
      }
      if (rec.searched && process.env.TARGET === 'hard') {
        target.fill(0, 0, nc); target[rec.chosen] = 1;
      } else if (rec.searched) {
        let mx = -1;
        for (let c = 0; c < nc; c++) if (rec.win[c] > mx) mx = rec.win[c];
        for (let c = 0; c < nc; c++) {
          target[c] = rec.win[c] >= 0 ? Math.exp((rec.win[c] - mx) / TAU) : 0;
          tsum += target[c];
        }
        for (let c = 0; c < nc; c++) target[c] /= tsum;
      } else {
        target.fill(0, 0, nc); target[rec.chosen] = 1;
      }
      let mx = -Infinity;
      for (let c = 0; c < nc; c++) { if (rec.searched && rec.win[c] < 0) continue; if (scores[c] > mx) mx = scores[c]; }
      let psum = 0;
      for (let c = 0; c < nc; c++) {
        if (rec.searched && rec.win[c] < 0) { probs[c] = 0; continue; }
        probs[c] = Math.exp(scores[c] - mx); psum += probs[c];
      }
      const w = (rec.searched ? 1 : 0.3) / BATCH;
      dpre.fill(0);
      for (let c = 0; c < nc; c++) {
        probs[c] /= psum;
        lossSum += -target[c] * Math.log(Math.max(probs[c], 1e-9)) * (rec.searched ? 1 : 0.3);
        const dsc = (probs[c] - target[c]) * w;
        const h1 = h1s.subarray(c * H, c * H + H), h2 = h2s.subarray(c * H, c * H + H);
        gb3[0] += dsc;
        for (let j = 0; j < H; j++) {
          gW3[j] += dsc * h2[j];
          dh2pre[j] = dsc * P.W3[j] * (1 - h2[j] * h2[j]);
          gb2[j] += dh2pre[j];
        }
        for (let a = 0; a < H; a++) {
          let s = 0;
          const row = a * H, ha = h1[a];
          for (let j = 0; j < H; j++) { gW2[row + j] += ha * dh2pre[j]; s += P.W2[row + j] * dh2pre[j]; }
          dh1pre[a] = s * (1 - ha * ha);
          dpre[a] += dh1pre[a];
        }
        const fl = rec.feats[c];
        for (let f = 0; f < fl.length; f++) {
          if (!fl[f][1]) continue;
          const row = fl[f][0] * H, fv = fl[f][1];
          for (let j = 0; j < H; j++) gW1c[row + j] += fv * dh1pre[j];
        }
      }
      for (let j = 0; j < H; j++) gb1[j] += dpre[j];
      for (let a = 0; a < IN_S; a++) {
        if (!rec.xs[a]) continue;
        const row = a * H, xv = rec.xs[a];
        for (let j = 0; j < H; j++) gW1s[row + j] += xv * dpre[j];
      }
      seen++; inBatch++;
      if (inBatch >= BATCH) {
        if (ANCHOR) for (let pi = 0; pi < params.length; pi++) for (let i2 = 0; i2 < params[pi].length; i2++) grads[pi][i2] += ANCHOR * (params[pi][i2] - p0[pi][i2]);
        adamStep(params, grads, opt, lr); inBatch = 0;
      }
    }
    if (inBatch) adamStep(params, grads, opt, lr);
    console.log(`[train-policy ${role}] epoch ${ep + 1}/${epochs} lr=${lr} loss=${(lossSum / seen).toFixed(4)} valAcc=${valAccuracy().toFixed(4)} sec=${((Date.now() - t0) / 1000).toFixed(0)}`);
  }
  const acc1 = valAccuracy();
  fs.writeFileSync(process.env.CKPT_OUT, JSON.stringify({ role, valAccBefore: acc0, valAccAfter: acc1, trainN: trainIdx.length, valN: valIdx.length, ...dumpPolicy(ac) }));
  console.log('[train-policy-result] ' + JSON.stringify({ role, valAccBefore: +acc0.toFixed(4), valAccAfter: +acc1.toFixed(4), trainN: trainIdx.length, valN: valIdx.length }));
}

// ---------- Value net training ----------
function trainValue() {
  const files = (process.env.DATA || '').split(',');
  const epochs = parseInt(process.env.EPOCHS || '3', 10);
  const lr0 = parseFloat(process.env.LR || '0.0003');
  const ds = loadDataset(files);
  const vn = makeValue();
  const seed = JSON.parse(fs.readFileSync(CHAMP_F_CKPT, 'utf8'));
  loadValueInit(vn, seed.models.farmerA);
  const V = vn.V;
  const params = [V.W1, V.b1, V.W2, V.b2, V.W3, V.b3];
  const grads = params.map(p => new Float32Array(p.length));
  const [gW1, gb1, gW2, gb2, gW3, gb3] = grads;
  const opt = makeAdam(params);
  const rec = {};
  const trainIdx = [], valIdx = [];
  for (let i = 0; i < ds.n; i++) (i % 20 === 0 ? valIdx : trainIdx).push(i);
  console.log(`[train-value] dataset=${ds.n} train=${trainIdx.length} val=${valIdx.length}`);
  const cache = { h1: new Float32Array(H), h2: new Float32Array(H) };
  function valMetrics() {
    let brier = 0, ll = 0, baseRate = 0;
    for (const i of valIdx) { readRecord(ds, i, rec); baseRate += rec.outcome; }
    baseRate /= valIdx.length;
    let brierBase = 0, llBase = 0;
    for (const i of valIdx) {
      readRecord(ds, i, rec);
      const p = valueForward(vn, rec.xs);
      const y = rec.outcome;
      brier += (p - y) * (p - y);
      ll += -(y * Math.log(Math.max(p, 1e-9)) + (1 - y) * Math.log(Math.max(1 - p, 1e-9)));
      brierBase += (baseRate - y) * (baseRate - y);
      llBase += -(y * Math.log(baseRate) + (1 - y) * Math.log(1 - baseRate));
    }
    const n = valIdx.length;
    return { brier: brier / n, logloss: ll / n, baseRate, brierBase: brierBase / n, loglossBase: llBase / n };
  }
  console.log('[train-value] val before ' + JSON.stringify(valMetrics()));
  const BATCH = 64;
  const dh1pre = new Float32Array(H), dh2pre = new Float32Array(H);
  for (let ep = 0; ep < epochs; ep++) {
    const lr = lr0 * Math.pow(0.5, ep);
    for (let i = trainIdx.length - 1; i > 0; i--) { const j = (rng() * (i + 1)) | 0; const t = trainIdx[i]; trainIdx[i] = trainIdx[j]; trainIdx[j] = t; }
    let lossSum = 0, inBatch = 0;
    const t0 = Date.now();
    for (const i of trainIdx) {
      readRecord(ds, i, rec);
      const p = valueForward(vn, rec.xs, cache);
      const y = rec.outcome;
      lossSum += -(y * Math.log(Math.max(p, 1e-9)) + (1 - y) * Math.log(Math.max(1 - p, 1e-9)));
      const dlogit = (p - y) / BATCH;
      gb3[0] += dlogit;
      for (let j = 0; j < H; j++) {
        gW3[j] += dlogit * cache.h2[j];
        dh2pre[j] = dlogit * V.W3[j] * (1 - cache.h2[j] * cache.h2[j]);
        gb2[j] += dh2pre[j];
      }
      for (let a = 0; a < H; a++) {
        let s = 0;
        const row = a * H, ha = cache.h1[a];
        for (let j = 0; j < H; j++) { gW2[row + j] += ha * dh2pre[j]; s += V.W2[row + j] * dh2pre[j]; }
        dh1pre[a] = s * (1 - ha * ha);
        gb1[a] += dh1pre[a];
      }
      for (let a = 0; a < IN_S; a++) {
        if (!rec.xs[a]) continue;
        const row = a * H, xv = rec.xs[a];
        for (let j = 0; j < H; j++) gW1[row + j] += xv * dh1pre[j];
      }
      if (++inBatch >= BATCH) { adamStep(params, grads, opt, lr); inBatch = 0; }
    }
    if (inBatch) adamStep(params, grads, opt, lr);
    console.log(`[train-value] epoch ${ep + 1}/${epochs} lr=${lr} loss=${(lossSum / trainIdx.length).toFixed(4)} val=${JSON.stringify(valMetrics())} sec=${((Date.now() - t0) / 1000).toFixed(0)}`);
  }
  const vm = valMetrics();
  const Vd = {};
  for (const k in V) Vd[k] = Array.from(V[k]);
  fs.writeFileSync(process.env.CKPT_OUT, JSON.stringify({ val: vm, V: Vd }));
  console.log('[train-value-result] ' + JSON.stringify(vm));
}

// ---------- Value-leaf search (route 5) ----------
let VALUE_NET = null;
const leafStats = { decisions: 0, searched: 0, totalMs: 0, evals: 0 };
function searchChooseLeaf(visible, moves) {
  const t0 = Date.now();
  leafStats.decisions++;
  const pols = seatPolicy();
  const ctx = {
    hand: visible.hand, seat: visible.seat, landlord: visible.landlord, counts: visible.counts,
    last: visible.last, lastPlayer: visible.lastPlayer, played: visible.played,
    bombsPlayed: visible.bombsPlayed, turns: visible.turns, prevTrickWinner: visible.prevTrickWinner,
    playedBy: visible.playedBy, bombsBy: visible.bombsBy, passBy: visible.passBy
  };
  const { keep, scores } = scoreMoves(pols[visible.seat], ctx, moves);
  const order = keep.map((mi, i) => ({ mi, s: scores[i] })).sort((a, b) => b.s - a.s);
  if (order.length === 1 || order[0].s - order[1].s > MARGIN_SKIP) {
    leafStats.totalMs += Date.now() - t0;
    return order[0].mi;
  }
  const candSet = new Set(order.slice(0, K).map(o => o.mi));
  for (const mi of keep) {
    const t = moves[mi].t;
    if (t === T.PASS || t === T.BOMB || t === T.ROCKET) candSet.add(mi);
  }
  const cands = [...candSet];
  const totalCards = visible.counts[0] + visible.counts[1] + visible.counts[2];
  let dets = DETS;
  if (totalCards <= 12) dets = DETS * 2;
  if (totalCards <= 7) dets = DETS * 4;
  const vals = new Float64Array(cands.length);
  const searcherIsLandlord = visible.seat === visible.landlord;
  for (let d = 0; d < dets; d++) {
    const hands = determinize(visible);
    const base = {
      hands, landlord: visible.landlord, cur: visible.seat, last: visible.last,
      lastPlayer: visible.lastPlayer, passStreak: visible.passStreak,
      played: visible.played, playedBy: visible.playedBy, bombsBy: visible.bombsBy,
      passBy: visible.passBy, bombsPlayed: visible.bombsPlayed,
      prevTrickWinner: visible.prevTrickWinner, turns: visible.turns
    };
    for (let ci = 0; ci < cands.length; ci++) {
      const st = cloneState(base);
      let w0 = applyMove(st, moves[cands[ci]]);
      const TRUNC = parseInt(process.env.TRUNC || '0', 10);
      for (let ts = 0; w0 < 0 && ts < TRUNC; ts++) {
        const seat2 = st.cur;
        const mv2s = L.genMoves(st.hands[seat2], st.last);
        const sm = scoreMoves(pols[seat2], ctxOf(st, seat2), mv2s);
        w0 = applyMove(st, mv2s[sm.keep[pickByScores(sm.scores, 0)]]);
      }
      let v;
      if (w0 >= 0) {
        v = (w0 === visible.landlord) === searcherIsLandlord ? 1 : 0;
      } else {
        const xs = stateFeatures(ctxOf(st, st.cur)).xs;
        const p = valueForward(VALUE_NET, xs); // P(st.cur camp wins)
        const sameCamp = (st.cur === visible.landlord) === searcherIsLandlord;
        v = sameCamp ? p : 1 - p;
      }
      vals[ci] += v;
      leafStats.evals++;
    }
  }
  let best = 0;
  for (let i = 1; i < cands.length; i++) if (vals[i] > vals[best]) best = i;
  leafStats.searched++;
  leafStats.totalMs += Date.now() - t0;
  return cands[best];
}

// ---------- Eval ----------
function playGameKinds(kinds) { // kinds[seat]: 'greedy' | 'search' | 'leaf'
  const st = newState(dealSeeded());
  const pols = seatPolicy();
  let guard = 0;
  while (guard++ < 600) {
    const seat = st.cur;
    const moves = L.genMoves(st.hands[seat], st.last);
    let mv;
    if (kinds[seat] === 'search') mv = moves[searchChoose(visibleOf(st, seat), moves)];
    else if (kinds[seat] === 'leaf') mv = moves[searchChooseLeaf(visibleOf(st, seat), moves)];
    else {
      const { keep, scores } = scoreMoves(pols[seat], ctxOf(st, seat), moves);
      mv = moves[keep[pickByScores(scores, 0)]];
    }
    const w = applyMove(st, mv);
    if (w >= 0) return w;
  }
  return st.landlord;
}
function runEvalKinds(kinds, games, label) {
  const t0 = Date.now();
  let landlordWins = 0;
  for (let g = 0; g < games; g++) {
    if (playGameKinds(kinds) === 0) landlordWins++;
    if ((g + 1) % 200 === 0) console.log(`[eval ${label}] ${g + 1}/${games} landlordWin=${(landlordWins / (g + 1)).toFixed(3)} elapsed=${((Date.now() - t0) / 1000).toFixed(0)}s`);
  }
  const sec = (Date.now() - t0) / 1000;
  const res = {
    label, games, seed: SEED, dets: DETS, landlordWins,
    landlordWinRate: +(landlordWins / games).toFixed(4),
    farmerWinRate: +(1 - landlordWins / games).toFixed(4),
    sec: +sec.toFixed(1),
    searchAvgStepMsSearched: searchStats.searched ? +(searchStats.totalMs / searchStats.searched).toFixed(1) : null,
    leafAvgStepMsSearched: leafStats.searched ? +(leafStats.totalMs / leafStats.searched).toFixed(1) : null,
    leafAvgStepMsAll: leafStats.decisions ? +(leafStats.totalMs / leafStats.decisions).toFixed(1) : null
  };
  console.log('[eval-result] ' + JSON.stringify(res));
  if (OUT) fs.writeFileSync(OUT, JSON.stringify(res, null, 1));
  return res;
}
function evalMain() {
  const kind = process.env.EVAL_KIND;
  const games = GAMES;
  if (kind === 'distF-policy' || kind === 'distF-search') {
    const distF = makePolicy();
    loadPolicyFull(distF, JSON.parse(fs.readFileSync(process.env.DIST_F, 'utf8')));
    let distFB = distF;
    if (process.env.DIST_FB) { distFB = makePolicy(); loadPolicyFull(distFB, JSON.parse(fs.readFileSync(process.env.DIST_FB, 'utf8'))); }
    POLICIES = [champ.landlord, distF, distFB];
    runEvalKinds(kind === 'distF-policy' ? ['greedy', 'greedy', 'greedy'] : ['greedy', 'search', 'search'], games, kind);
  } else if (kind === 'distL-policy' || kind === 'distL-search') {
    const distL = makePolicy();
    loadPolicyFull(distL, JSON.parse(fs.readFileSync(process.env.DIST_L, 'utf8')));
    POLICIES = [distL, champ.farmerA, champ.farmerB];
    runEvalKinds(kind === 'distL-policy' ? ['greedy', 'greedy', 'greedy'] : ['search', 'greedy', 'greedy'], games, kind);
  } else if (kind === 'leaf') {
    VALUE_NET = makeValue();
    const vd = JSON.parse(fs.readFileSync(process.env.VALUE_CKPT, 'utf8'));
    for (const k in VALUE_NET.V) if (vd.V[k]) VALUE_NET.V[k].set(vd.V[k]);
    POLICIES = [champ.landlord, champ.farmerA, champ.farmerB];
    runEvalKinds(['greedy', 'leaf', 'leaf'], games, kind);
  } else { console.error('unknown EVAL_KIND ' + kind); process.exit(1); }
}

function main() {
  if (MODE === 'gen') genData();
  else if (MODE === 'train-policy') trainPolicy();
  else if (MODE === 'train-value') trainValue();
  else if (MODE === 'eval') evalMain();
  else { console.error('unknown MODE ' + MODE); process.exit(1); }
}

main();
