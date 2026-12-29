'use strict';
// Round-robin evaluation of ckpt1..4.json to pick a frozen baseline model.
const fs = require('fs');
const path = require('path');
const { makeModel, loadParams, playGame, policyChoose, greedyHeuristicChoose, duelLandlord } = require('./league.js');

const dir = __dirname;
const models = [];
for (let i = 1; i <= 4; i++) {
  const p = path.join(dir, `ckpt${i}.json`);
  if (!fs.existsSync(p)) { console.log('missing ' + p); continue; }
  const data = JSON.parse(fs.readFileSync(p, 'utf8'));
  const m = makeModel('ckpt' + i, { temp: 1, eps: 0, lr: 0, frozen: true });
  loadParams(m, data.params);
  m.sourceGames = data.games;
  models.push(m);
  console.log(`ckpt${i}: source games=${data.games}`);
}

const N = 100; // games per direction
const scores = {};
for (const m of models) scores[m.name] = { pairAvg: 0, pairs: 0, vsHeur: 0 };

for (const a of models) {
  for (const b of models) {
    if (a === b) continue;
    const l = duelLandlord(a, b, N);
    const f = 1 - duelLandlord(b, a, N);
    const avg = (l + f) / 2;
    console.log(`${a.name} vs ${b.name}: landlord=${l.toFixed(3)} farmer=${f.toFixed(3)} avg=${avg.toFixed(3)}`);
    scores[a.name].pairAvg += avg;
    scores[a.name].pairs++;
  }
}

const heur = (hand, isL, nN, pN, last, moves) => ({ chosen: greedyHeuristicChoose(moves, last) });
for (const m of models) {
  const pol = (hand, isL, nN, pN, last, moves) => policyChoose(m, hand, isL, nN, pN, last, moves, 'greedy');
  let wins = 0; const M = 200;
  for (let i = 0; i < M; i++) if (playGame(0, [pol, heur, heur], false).winner === 0) wins++;
  scores[m.name].vsHeur = wins / M;
  console.log(`${m.name} vs heuristic-greedy (landlord): ${scores[m.name].vsHeur.toFixed(3)}`);
}

let best = null, bestScore = -1;
for (const m of models) {
  const s = scores[m.name];
  const combined = (s.pairAvg / Math.max(s.pairs, 1)) * 0.7 + s.vsHeur * 0.3;
  console.log(`${m.name}: pairAvg=${(s.pairAvg / s.pairs).toFixed(3)} vsHeur=${s.vsHeur.toFixed(3)} combined=${combined.toFixed(3)}`);
  if (combined > bestScore) { bestScore = combined; best = m; }
}
console.log('BEST=' + best.name + ' combined=' + bestScore.toFixed(3));

const out = { source: best.name, games: best.sourceGames, pickedAt: new Date().toISOString(), params: {} };
for (const k in best.P) out.params[k] = Array.from(best.P[k]);
fs.writeFileSync(path.join(dir, 'baseline.json'), JSON.stringify(out));
console.log('baseline.json written from ' + best.name);
