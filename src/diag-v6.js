'use strict';
// Large-sample tournament: cross-play matrix of landlords x farmer pairs.
// Greedy (argmax) play, 2000 games/cell. Sharded by SHARD/NSHARDS env.
const fs = require('fs');
const path = require('path');
const L = require('./league.js');
const T = L.T;
const SHARD = parseInt(process.env.SHARD || '0', 10);
const NSHARDS = parseInt(process.env.NSHARDS || '4', 10);
const GAMES = parseInt(process.env.GAMES || '2000', 10);
function handCount(c) { let n = 0; for (let r = 3; r <= 17; r++) n += c[r]; return n; }
function stateFeatures84(ctx) {
  const { hand, seat, landlord, counts, last, lastPlayer, played, bombsPlayed, turns } = ctx;
  const xs = new Float32Array(84);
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
  return { xs, isL, partner, partnerN, oppMin, unseenMax };
}

function candFeatures84(mv, ctx, sf) {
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
function stateFeatures35(ctx) {
  const { hand, seat, landlord, counts, last, lastPlayer, played, bombsPlayed, turns } = ctx;
  const xs = new Float32Array(35);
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

function candFeatures35(mv, ctx, sf) {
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

function forwardPolicyG(agent, xs, candsFeats) {
  const P = agent.P, H = agent.H, IN_S = agent.IN_S, n = candsFeats.length;
  const pre = new Float32Array(H);
  for (let j = 0; j < H; j++) { let s = P.b1[j]; for (let i = 0; i < IN_S; i++) if (xs[i]) s += xs[i] * P.W1s[i * H + j]; pre[j] = s; }
  const scores = new Float32Array(n);
  for (let ci = 0; ci < n; ci++) {
    const h1 = new Float32Array(H), h2 = new Float32Array(H);
    for (let j = 0; j < H; j++) { let s = pre[j]; for (const [fi, fv] of candsFeats[ci]) if (fv) s += fv * P.W1c[fi * H + j]; h1[j] = Math.tanh(s); }
    for (let j = 0; j < H; j++) { let s = P.b2[j]; for (let i = 0; i < H; i++) s += h1[i] * P.W2[i * H + j]; h2[j] = Math.tanh(s); }
    let sc = P.b3[0]; for (let i = 0; i < H; i++) sc += h2[i] * P.W3[i];
    scores[ci] = sc;
  }
  return scores;
}
function acChooser(agent) {
  return (ctx, moves) => {
    const sf = agent.stateFn(ctx);
    const feats = moves.map(mv => agent.candFn(mv, ctx, sf));
    const scores = forwardPolicyG(agent, sf.xs, feats);
    let best = 0; for (let i = 1; i < scores.length; i++) if (scores[i] > scores[best]) best = i;
    return { chosen: best };
  };
}
function oldChooser(m) {
  return (ctx, moves) => {
    const res = L.policyChoose(m, ctx.hand, ctx.seat === ctx.landlord,
      ctx.counts[(ctx.seat + 1) % 3], ctx.counts[(ctx.seat + 2) % 3], ctx.last, moves, 'greedy');
    return { chosen: res.chosen };
  };
}
function loadACAgent(file, name, gen) {
  const data = JSON.parse(fs.readFileSync(path.join(__dirname, file), 'utf8'));
  const d = data.models[name];
  const dims = gen === 84 ? { IN_S: 84, IN_C: 30, H: 128, stateFn: stateFeatures84, candFn: candFeatures84 }
                          : { IN_S: 35, IN_C: 26, H: 64, stateFn: stateFeatures35, candFn: candFeatures35 };
  const P = {};
  for (const k of ['W1s','W1c','b1','W2','b2','W3','b3']) P[k] = Float32Array.from(d.P[k]);
  return Object.assign({ P }, dims);
}
function loadGen23(file, name) {
  const data = JSON.parse(fs.readFileSync(path.join(__dirname, file), 'utf8'));
  const m = L.makeModel('g23', { temp: 1, eps: 0, lr: 0, frozen: true });
  L.loadParams(m, name ? data.models[name].params : (data.params || data));
  return m;
}
function evalMatch(landlordChooser, farmerChoosers, games) {
  let landlordWins = 0;
  const choosers = [landlordChooser, farmerChoosers[0], farmerChoosers[1]];
  for (let g = 0; g < games; g++) { const res = playGame(0, choosers, false); if (res.winner === 0) landlordWins++; }
  return landlordWins;
}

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



// ---------- v6 step-0 diagnosis: farmer endgame lead choices vs landlord card count ----------
const V6GAMES = parseInt(process.env.GAMES || '4000', 10);
const landlord = acChooser(loadACAgent('v4-2-ckpt.json', 'landlord', 84));
const farmerA = acChooser(loadACAgent('v4-4-ckpt.json', 'farmerA', 84));
const farmerB = acChooser(loadACAgent('v4-4-ckpt.json', 'farmerB', 84));

const st = {
  games: 0, farmerWins: 0,
  leadAtL1: 0, leadSingleAtL1: 0, leadSingleBeatenAtL1: 0, leadNonSingleAtL1: 0, singleOnlyAtL1: 0,
  leadAtL2: 0, leadSingleAtL2: 0,
  leadAtL3plus: 0, leadSingleAtL3plus: 0,
  landlordLeadAtF1: 0, landlordLeadSingleAtF1: 0,
  gamesWithL1FarmerLead: 0, farmerWinsWithL1SingleLead: 0, gamesWithL1SingleLead: 0
};

for (let g = 0; g < V6GAMES; g++) {
  const { hands, bottom } = L.deal();
  for (const r of bottom) hands[0][r]++;
  const played = new Int8Array(18);
  let bombsPlayed = 0, cur = 0, last = null, lastPlayer = -1, passStreak = 0, turns = 0, prevTrickWinner = -1, winner = -1;
  let hadL1SingleLead = false, hadL1FarmerLead = false;
  while (winner < 0 && turns < 600) {
    turns++;
    const moves = L.genMoves(hands[cur], last);
    const counts = [handCount(hands[0]), handCount(hands[1]), handCount(hands[2])];
    const ctx = { hand: hands[cur], seat: cur, landlord: 0, counts, last, lastPlayer, played, bombsPlayed, turns, prevTrickWinner };
    const chooser = cur === 0 ? landlord : (cur === 1 ? farmerA : farmerB);
    const res = chooser(ctx, moves);
    const mv = moves[res.chosen];
    const isLead = last === null;
    if (isLead && cur !== 0) {
      const lc = counts[0];
      const hasNonSingle = moves.some(m => m.t !== T.SINGLE);
      if (lc === 1) {
        st.leadAtL1++; hadL1FarmerLead = true;
        if (mv.t === T.SINGLE) { st.leadSingleAtL1++; hadL1SingleLead = true; if (!hasNonSingle) st.singleOnlyAtL1++; }
        else st.leadNonSingleAtL1++;
      } else if (lc === 2) { st.leadAtL2++; if (mv.t === T.SINGLE) st.leadSingleAtL2++; }
      else { st.leadAtL3plus++; if (mv.t === T.SINGLE) st.leadSingleAtL3plus++; }
    }
    if (isLead && cur === 0) {
      const fc = Math.min(counts[1], counts[2]);
      if (fc === 1) { st.landlordLeadAtF1++; if (mv.t === T.SINGLE) st.landlordLeadSingleAtF1++; }
    }
    // landlord beating a farmer's L1 single lead -> landlord empties and wins
    if (cur === 0 && last && last.t === T.SINGLE && lastPlayer !== 0 && counts[0] === 1 && mv.t === T.SINGLE) st.leadSingleBeatenAtL1++;
    if (mv.t === T.PASS) {
      passStreak++;
      if (passStreak >= 2) { prevTrickWinner = lastPlayer; last = null; cur = lastPlayer; passStreak = 0; continue; }
    } else {
      for (const [r, k] of mv.use) { hands[cur][r] -= k; played[r] += k; }
      if (mv.t === T.BOMB || mv.t === T.ROCKET) bombsPlayed++;
      if (handCount(hands[cur]) === 0) { winner = cur; break; }
      last = mv; lastPlayer = cur; passStreak = 0;
    }
    cur = (cur + 1) % 3;
  }
  if (winner < 0) winner = 0;
  st.games++;
  if (winner !== 0) st.farmerWins++;
  if (hadL1FarmerLead) st.gamesWithL1FarmerLead++;
  if (hadL1SingleLead) { st.gamesWithL1SingleLead++; if (winner !== 0) st.farmerWinsWithL1SingleLead++; }
}
st.farmerWinRate = st.farmerWins / st.games;
st.leadSingleRateAtL1 = st.leadAtL1 ? st.leadSingleAtL1 / st.leadAtL1 : null;
st.leadSingleRateAtL2 = st.leadAtL2 ? st.leadSingleAtL2 / st.leadAtL2 : null;
st.leadSingleRateAtL3plus = st.leadAtL3plus ? st.leadSingleAtL3plus / st.leadAtL3plus : null;
st.farmerWinRateWithL1SingleLead = st.gamesWithL1SingleLead ? st.farmerWinsWithL1SingleLead / st.gamesWithL1SingleLead : null;
console.log(JSON.stringify(st, null, 1));
require('fs').writeFileSync('weights/diag-v6-result.json', JSON.stringify(st, null, 1));
