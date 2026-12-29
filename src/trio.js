'use strict';
// Dou Dizhu trio training: three separate seat models (landlord / farmerA / farmerB).
// Phase 1: all three train with a greedy-leaning policy to find solid basic lines.
// Phase 2: the trio is frozen; an exploiter model trains against it seat by seat
//          to attack its weaknesses, with per-seat weakness statistics.
// Reuses the engine/model code from league.js.
const http = require('http');
const fs = require('fs');
const path = require('path');
const { T, playGame, makeModel, loadParams, dumpParams, policyChoose, greedyHeuristicChoose } = require('./league.js');

const PORT = parseInt(process.env.PORT || '25911', 10);
const TRIO_ID = process.env.TRIO_ID || '1';
const BASELINE_PATH = process.env.BASELINE ? path.resolve(process.env.BASELINE) : path.join(__dirname, 'baseline.json');
const CKPT = process.env.CKPT ? path.resolve(process.env.CKPT) : path.join(__dirname, `trio${TRIO_ID}-ckpt.json`);
const PHASE1_GAMES = parseInt(process.env.PHASE1_GAMES || '300000', 10);
const PHASE2_GAMES = parseInt(process.env.PHASE2_GAMES || '300000', 10);
const EVAL_EVERY = parseInt(process.env.EVAL_EVERY || '2000', 10);
const BENCH_SECONDS = parseInt(process.env.BENCH_SECONDS || '0', 10);

const GREEDY_CFG = { temp: 0.35, eps: 0.03, lr: 0.001 };
const EXPLOITER_CFG = { temp: 0.8, eps: 0.05, lr: 0.001 };

const stats = {
  phase: 1, games: 0, phaseGames: 0, turns: 0, startTime: Date.now(),
  evalHistory: [], weaknessReports: [], phase1FinalEval: null
};
let L, FA, FB, E;           // trainable models
let vL, vFA, vFB;           // frozen victim copies (phase 2)
let baseline = null;        // frozen baseline-v1 (reference only)

function frozenCopy(m, name) {
  const c = makeModel(name, { temp: 1, eps: 0, lr: 0, frozen: true });
  loadParams(c, dumpParams(m));
  return c;
}

function init() {
  L = makeModel('landlord', GREEDY_CFG);
  FA = makeModel('farmerA', GREEDY_CFG);
  FB = makeModel('farmerB', GREEDY_CFG);
  E = makeModel('exploiter', EXPLOITER_CFG);
  baseline = makeModel('baseline', { temp: 1, eps: 0, lr: 0, frozen: true });
  try {
    const data = JSON.parse(fs.readFileSync(BASELINE_PATH, 'utf8'));
    loadParams(baseline, data.params || data);
    baseline.sourceGames = data.games || null;
    console.log('baseline-v1 loaded (source games=' + baseline.sourceGames + ')');
  } catch (e) { console.log('baseline load failed: ' + e.message); }
  loadCkpt();
  if (stats.phase === 2) freezeVictims();
}

function freezeVictims() {
  vL = frozenCopy(L, 'victim-landlord');
  vFA = frozenCopy(FA, 'victim-farmerA');
  vFB = frozenCopy(FB, 'victim-farmerB');
}

function chooserOf(m, mode) {
  return (hand, isL, nN, pN, last, moves) => policyChoose(m, hand, isL, nN, pN, last, moves, mode || (m.frozen ? 'greedy' : 'sample'));
}

function updateModel(m, traj, reward, isLandlordSeat) {
  const base = isLandlordSeat ? m.baselines.landlord : m.baselines.farmer;
  const adv = reward - base;
  if (isLandlordSeat) m.baselines.landlord += 0.01 * (reward - base);
  else m.baselines.farmer += 0.01 * (reward - base);
  trainSteps(m, traj, adv);
}

// league.js keeps backwardTurn/adamStep internal; re-implement minimal training via exported forward pieces is
// not possible, so trio.js carries its own copies (kept in sync with league.js).
const IN_S = 23, H = 64;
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
function trainSteps(m, traj, adv) {
  for (const step of traj) backwardTurn(m, step.xs, step.cands, step.fwd, step.probs, step.chosen, adv);
  adamStep(m);
}

// ---------- Phase 1: greedy trio ----------
function phase1Game() {
  const { winner, traj, turns } = playGame(0, [chooserOf(L), chooserOf(FA), chooserOf(FB)], true);
  stats.turns += turns;
  const landlordWon = winner === 0;
  updateModel(L, traj[0], landlordWon ? 1 : -1, true);
  updateModel(FA, traj[1], landlordWon ? -1 : 1, false);
  updateModel(FB, traj[2], landlordWon ? -1 : 1, false);
  L.gamesPlayed++; FA.gamesPlayed++; FB.gamesPlayed++;
}

// ---------- Phase 2: exploiter vs frozen trio ----------
function phase2Game() {
  const seat = stats.phaseGames % 3; // 0: E landlord, 1: E farmerA, 2: E farmerB
  const seats = [vL, vFA, vFB];
  seats[seat] = E;
  const { winner, traj, turns } = playGame(0, seats.map(m => chooserOf(m)), true);
  stats.turns += turns;
  const landlordWon = winner === 0;
  const eReward = seat === 0 ? (landlordWon ? 1 : -1) : (landlordWon ? -1 : 1);
  updateModel(E, traj[seat], eReward, seat === 0);
  E.gamesPlayed++;
}

// ---------- Evaluation ----------
function landlordWinRate(landlordModel, farmerModelA, farmerModelB, N) {
  let wins = 0;
  for (let i = 0; i < N; i++) {
    if (playGame(0, [chooserOf(landlordModel, 'greedy'), chooserOf(farmerModelA, 'greedy'), chooserOf(farmerModelB, 'greedy')], false).winner === 0) wins++;
  }
  return wins / N;
}

function evalPhase1() {
  const N = 100;
  const trioSelf = landlordWinRate(L, FA, FB, N);
  const trioLandlordVsBaseline = landlordWinRate(L, baseline, baseline, N);
  const baselineLandlordVsTrioFarmers = landlordWinRate(baseline, FA, FB, N);
  const heur = (hand, isL, nN, pN, last, moves) => ({ chosen: greedyHeuristicChoose(moves, last) });
  let hw = 0;
  for (let i = 0; i < N; i++) if (playGame(0, [chooserOf(L, 'greedy'), heur, heur], false).winner === 0) hw++;
  const ev = {
    phase: 1, games: stats.games, phaseGames: stats.phaseGames,
    trioLandlordWinRate: +trioSelf.toFixed(3),
    landlordVsBaselineFarmers: +trioLandlordVsBaseline.toFixed(3),
    farmersVsBaselineLandlord: +(1 - baselineLandlordVsTrioFarmers).toFixed(3),
    landlordVsHeuristic: +(hw / N).toFixed(3),
    elapsedSec: Math.round((Date.now() - stats.startTime) / 1000)
  };
  stats.evalHistory.push(ev);
  console.log(`[eval:p1] games=${ev.games} trioL=${ev.trioLandlordWinRate} LvsBase=${ev.landlordVsBaselineFarmers} FvsBase=${ev.farmersVsBaselineLandlord} LvsHeur=${ev.landlordVsHeuristic}`);
  return ev;
}

function evalPhase2() {
  const N = 100;
  const eLandlord = landlordWinRate(E, vFA, vFB, N);
  const eFarmerA = 1 - landlordWinRate(vL, E, vFB, N);
  const eFarmerB = 1 - landlordWinRate(vL, vFA, E, N);
  const ref = stats.phase1FinalEval;
  const ev = {
    phase: 2, games: stats.games, phaseGames: stats.phaseGames,
    exploiterLandlordWinRate: +eLandlord.toFixed(3),
    exploiterFarmerAWinRate: +eFarmerA.toFixed(3),
    exploiterFarmerBWinRate: +eFarmerB.toFixed(3),
    trioLandlordReference: ref ? ref.trioLandlordWinRate : null,
    trioFarmerReference: ref ? +(1 - ref.trioLandlordWinRate).toFixed(3) : null,
    elapsedSec: Math.round((Date.now() - stats.startTime) / 1000)
  };
  stats.evalHistory.push(ev);
  console.log(`[eval:p2] games=${ev.games} eL=${ev.exploiterLandlordWinRate} eFA=${ev.exploiterFarmerAWinRate} eFB=${ev.exploiterFarmerBWinRate} (trio ref L=${ev.trioLandlordReference} F=${ev.trioFarmerReference})`);
  return ev;
}

// Weakness statistics: play exploiter vs frozen trio in all 3 seat configs and tally move usage.
function weaknessReport() {
  const N = 150;
  const tally = {};
  const mk = () => ({ moves: 0, bombs: 0, rockets: 0, passes: 0, passVsBomb: 0, facesBomb: 0, plane: 0, straight: 0 });
  const configs = [
    { name: 'E-landlord', seats: [E, vFA, vFB], eSeat: 0 },
    { name: 'E-farmerA', seats: [vL, E, vFB], eSeat: 1 },
    { name: 'E-farmerB', seats: [vL, vFA, E], eSeat: 2 }
  ];
  const report = { games: stats.games, configs: {} };
  for (const cfg of configs) {
    const tE = mk(), tOpp = mk();
    let eTeamWins = 0, totalTurns = 0;
    for (let g = 0; g < N; g++) {
      // instrumented game: wrap choosers to tally
      const wrapped = cfg.seats.map((m, seatIdx) => (hand, isL, nN, pN, last, moves) => {
        const res = policyChoose(m, hand, isL, nN, pN, last, moves, 'greedy');
        const mv = moves[res.chosen];
        const t = seatIdx === cfg.eSeat ? tE : tOpp;
        t.moves++;
        if (mv.t === T.BOMB) t.bombs++;
        if (mv.t === T.ROCKET) t.rockets++;
        if (mv.t === T.PASS) t.passes++;
        if (mv.t === T.PLANE || mv.t === T.PLANE1 || mv.t === T.PLANE2) t.plane++;
        if (mv.t === T.STRAIGHT || mv.t === T.PAIRST) t.straight++;
        if (last && (last.t === T.BOMB || last.t === T.ROCKET)) { t.facesBomb++; if (mv.t === T.PASS) t.passVsBomb++; }
        return res;
      });
      const { winner, turns } = playGame(0, wrapped, false);
      totalTurns += turns;
      const eWon = cfg.eSeat === 0 ? winner === 0 : winner !== 0;
      if (eWon) eTeamWins++;
    }
    const rate = (t, k) => +(t[k] / Math.max(t.moves, 1)).toFixed(3);
    report.configs[cfg.name] = {
      exploiterWinRate: +(eTeamWins / N).toFixed(3),
      avgTurns: +(totalTurns / N).toFixed(1),
      exploiter: { bombRate: rate(tE, 'bombs'), rocketRate: rate(tE, 'rockets'), passRate: rate(tE, 'passes'), passVsBomb: tE.facesBomb ? +(tE.passVsBomb / tE.facesBomb).toFixed(3) : null, planeRate: rate(tE, 'plane'), straightRate: rate(tE, 'straight') },
      trio: { bombRate: rate(tOpp, 'bombs'), rocketRate: rate(tOpp, 'rockets'), passRate: rate(tOpp, 'passes'), passVsBomb: tOpp.facesBomb ? +(tOpp.passVsBomb / tOpp.facesBomb).toFixed(3) : null, planeRate: rate(tOpp, 'plane'), straightRate: rate(tOpp, 'straight') }
    };
  }
  stats.weaknessReports.push(report);
  console.log('[weakness] ' + JSON.stringify(report));
  return report;
}

// ---------- Checkpoint ----------
function saveCkpt() {
  try {
    const data = {
      phase: stats.phase, games: stats.games, phaseGames: stats.phaseGames, turns: stats.turns,
      phase1FinalEval: stats.phase1FinalEval,
      evalHistory: stats.evalHistory.slice(-100), weaknessReports: stats.weaknessReports.slice(-20),
      models: {}
    };
    for (const m of [L, FA, FB, E]) {
      data.models[m.name] = { params: dumpParams(m), baselines: m.baselines, gamesPlayed: m.gamesPlayed, adamT: m.adamT };
    }
    fs.writeFileSync(CKPT, JSON.stringify(data));
  } catch (e) { /* ignore */ }
}
function loadCkpt() {
  try {
    if (!fs.existsSync(CKPT)) return;
    const data = JSON.parse(fs.readFileSync(CKPT, 'utf8'));
    stats.phase = data.phase || 1;
    stats.games = data.games || 0;
    stats.phaseGames = data.phaseGames || 0;
    stats.turns = data.turns || 0;
    stats.phase1FinalEval = data.phase1FinalEval || null;
    stats.evalHistory = data.evalHistory || [];
    stats.weaknessReports = data.weaknessReports || [];
    const byName = { landlord: L, farmerA: FA, farmerB: FB, exploiter: E };
    for (const name of Object.keys(byName)) {
      const saved = data.models && data.models[name];
      if (!saved) continue;
      loadParams(byName[name], saved.params);
      byName[name].baselines = saved.baselines || { landlord: 0, farmer: 0 };
      byName[name].gamesPlayed = saved.gamesPlayed || 0;
      byName[name].adamT = saved.adamT || 0;
    }
    console.log('trio checkpoint loaded: phase=' + stats.phase + ' games=' + stats.games);
  } catch (e) { console.log('trio ckpt load failed: ' + e.message); }
}

function statusJson() {
  const elapsed = (Date.now() - stats.startTime) / 1000;
  return {
    ok: true, app: 'ddz-trio', trioId: TRIO_ID,
    phase: stats.phase, games: stats.games, phaseGames: stats.phaseGames,
    phaseTarget: stats.phase === 1 ? PHASE1_GAMES : PHASE2_GAMES,
    gamesPerSec: +(stats.games / Math.max(elapsed, 0.001)).toFixed(2),
    elapsedSec: Math.round(elapsed),
    rssMB: Math.round(process.memoryUsage().rss / 1048576),
    phase1FinalEval: stats.phase1FinalEval,
    lastEval: stats.evalHistory[stats.evalHistory.length - 1] || null,
    lastWeakness: stats.weaknessReports[stats.weaknessReports.length - 1] || null
  };
}

function step() {
  if (stats.phase === 1) {
    phase1Game();
    stats.games++; stats.phaseGames++;
    if (stats.phaseGames % EVAL_EVERY === 0) evalPhase1();
    if (stats.phaseGames >= PHASE1_GAMES) {
      stats.phase1FinalEval = evalPhase1();
      freezeVictims();
      stats.phase = 2; stats.phaseGames = 0;
      console.log('[phase] phase 1 done at games=' + stats.games + '; trio frozen, exploiter phase starts');
      saveCkpt();
    }
  } else if (stats.phase === 2) {
    phase2Game();
    stats.games++; stats.phaseGames++;
    if (stats.phaseGames % EVAL_EVERY === 0) evalPhase2();
    if (stats.phaseGames % (EVAL_EVERY * 5) === 0) weaknessReport();
    if (stats.phaseGames >= PHASE2_GAMES) {
      evalPhase2();
      weaknessReport();
      stats.phase = 3;
      console.log('[phase] phase 2 done at games=' + stats.games + '; exploiter training complete');
      saveCkpt();
    }
  }
  if (stats.games % 1000 === 0) saveCkpt();
}

function main() {
  init();
  if (BENCH_SECONDS > 0) {
    const t0 = Date.now();
    while ((Date.now() - t0) / 1000 < BENCH_SECONDS && stats.phase < 3) step();
    console.log('[bench] done ' + JSON.stringify(statusJson()));
    process.exit(0);
  }
  const server = http.createServer((req, res) => {
    const url = req.url.split('?')[0];
    res.writeHead(200, { 'Content-Type': 'application/json' });
    if (url === '/' || url === '/status') res.end(JSON.stringify(statusJson(), null, 2));
    else if (url === '/curve') res.end(JSON.stringify(stats.evalHistory, null, 2));
    else if (url === '/weakness') res.end(JSON.stringify(stats.weaknessReports, null, 2));
    else if (url === '/health') res.end(JSON.stringify({ ok: true, phase: stats.phase, games: stats.games }));
    else res.end(JSON.stringify({ error: 'not found', routes: ['/', '/curve', '/weakness', '/health'] }));
  });
  server.listen(PORT, '0.0.0.0', () => console.log(`ddz-trio ${TRIO_ID} listening on port ${PORT}, phase=${stats.phase}`));
  function loop() {
    const chunkStart = Date.now();
    while (Date.now() - chunkStart < 50 && stats.phase < 3) step();
    if (stats.phase >= 3) { console.log('[done] all phases complete; server stays up for status'); return; }
    setImmediate(loop);
  }
  loop();
}

if (require.main === module) main();
