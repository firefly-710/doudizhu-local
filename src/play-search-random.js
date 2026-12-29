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
  return { keep, scores };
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
const seatPolicy = () => [champ.landlord, champ.farmerA, champ.farmerB];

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
  const { keep, scores } = scoreMoves(pols[visible.seat], ctx, moves);
  const order = keep.map((mi, i) => ({ mi, s: scores[i] })).sort((a, b) => b.s - a.s);
  if (order.length === 1) { searchStats.forced++; searchStats.totalMs += Date.now() - t0; return order[0].mi; }
  if (order[0].s - order[1].s > MARGIN_SKIP) {
    searchStats.skippedMargin++;
    searchStats.totalMs += Date.now() - t0;
    return order[0].mi;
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


// ---------- Play server: Muse landlord (seat 0) vs search farmers ----------
const http = require('http');
const RN = {3:'3',4:'4',5:'5',6:'6',7:'7',8:'8',9:'9',10:'10',11:'J',12:'Q',13:'K',14:'A',15:'2',16:'小王',17:'大王'};
const TN = {0:'过',1:'单',2:'对',3:'三条',4:'三带一',5:'三带二',6:'顺子',7:'连对',8:'飞机',9:'飞机带单',10:'飞机带对',11:'四带二',12:'四带两对',13:'炸弹',14:'火箭'};
function mvDesc(mv){ if(mv.t===T.PASS) return '过'; const cards=[]; for(const [r,k] of mv.use) for(let i=0;i<k;i++) cards.push(RN[r]); return TN[mv.t]+' '+cards.join(' '); }
function handDesc(h){ const c=[]; for(let r=17;r>=3;r--) for(let i=0;i<h[r];i++) c.push(RN[r]); return c.join(' '); }
let st=null, history=[], winner=-1, claudeSeat=0;
const SN=['地主','农民A','农民B'];
function newGame(seat){
  claudeSeat = seat;
  const hands = dealSeeded();
  st = newState(hands); history=[]; winner=-1;
  history.push('新局：Muse 坐'+SN[claudeSeat]+'，其余两家搜索版');
  aiTurns();
}
function stateJson(){
  const moves = (winner<0 && st.cur===claudeSeat) ? L.genMoves(st.hands[claudeSeat], st.last) : [];
  return {
    winner, turns: st.turns, claudeSeat,
    myHand: handDesc(st.hands[claudeSeat]),
    counts: [handCount(st.hands[0]),handCount(st.hands[1]),handCount(st.hands[2])],
    lastPlay: st.last ? mvDesc(st.last)+' (by '+SN[st.lastPlayer]+(st.lastPlayer===claudeSeat?'/Muse':'')+')' : '无(领出)',
    legalMoves: moves.map((m,i)=>i+': '+mvDesc(m)),
    history
  };
}
function aiTurns(){
  while(winner<0 && st.cur!==claudeSeat){
    const seat=st.cur;
    const moves=L.genMoves(st.hands[seat], st.last);
    const mv=moves[searchChoose(visibleOf(st,seat), moves)];
    const name=SN[seat];
    const w=applyMove(st,mv);
    history.push(name+': '+mvDesc(mv)+' (剩'+handCount(st.hands[seat])+'张)');
    if(w>=0){ winner=w; history.push('终局 winner='+w); }
  }
}
loadChamp();
newGame(0);
const srv=http.createServer((req,res)=>{
  const u=new URL(req.url,'http://x');
  res.setHeader('Content-Type','application/json');
  if(u.pathname==='/new'){ newGame(parseInt(u.searchParams.get('seat')||'0',10)); res.end(JSON.stringify(stateJson())); }
  else if(u.pathname==='/state'){ res.end(JSON.stringify(stateJson())); }
  else if(u.pathname==='/move'){
    if(winner>=0 || st.cur!==claudeSeat){ res.end(JSON.stringify(stateJson())); return; }
    const moves=L.genMoves(st.hands[claudeSeat], st.last);
    const idx=parseInt(u.searchParams.get('idx')||'0',10);
    const mv=moves[idx];
    const w=applyMove(st,mv);
    history.push('Muse('+SN[claudeSeat]+'): '+mvDesc(mv)+' (剩'+handCount(st.hands[claudeSeat])+'张)');
    if(w>=0){ winner=w; history.push('终局 winner='+w); }
    else aiTurns();
    res.end(JSON.stringify(stateJson()));
  } else { res.statusCode=404; res.end('{}'); }
});
srv.listen(25972,'127.0.0.1',()=>console.log('play-search-random on 25972'));
