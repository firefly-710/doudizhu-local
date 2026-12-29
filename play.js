'use strict';
// Large-sample tournament: cross-play matrix of landlords x farmer pairs.
// Greedy (argmax) play, 2000 games/cell. Sharded by SHARD/NSHARDS env.
const fs = require('fs');
const path = require('path');
const L = require('./src/league.js');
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
  const data = JSON.parse(fs.readFileSync(path.join(__dirname, 'weights', file), 'utf8'));
  const d = data.models[name];
  const dims = gen === 84 ? { IN_S: 84, IN_C: 30, H: 128, stateFn: stateFeatures84, candFn: candFeatures84 }
                          : { IN_S: 35, IN_C: 26, H: 64, stateFn: stateFeatures35, candFn: candFeatures35 };
  const P = {};
  for (const k of ['W1s','W1c','b1','W2','b2','W3','b3']) P[k] = Float32Array.from(d.P[k]);
  return Object.assign({ P }, dims);
}
function loadGen23(file, name) {
  const data = JSON.parse(fs.readFileSync(path.join(__dirname, 'weights', file), 'utf8'));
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


// ---------- interactive local game: you vs champion+rule ----------
// Usage: node play.js [landlord|farmer]   (default: landlord)
// Needs v4-2-ckpt.json and v4-4-ckpt.json in this directory.
const readline = require('readline');

function ruleWrap(chooser) {
  return (ctx, moves) => {
    const leading = !ctx.last || ctx.lastPlayer === ctx.seat;
    if (leading) {
      const isL = ctx.seat === ctx.landlord;
      const oppMin = isL ? Math.min(ctx.counts[(ctx.seat + 1) % 3], ctx.counts[(ctx.seat + 2) % 3]) : ctx.counts[ctx.landlord];
      if (oppMin === 1) {
        const keep = [];
        moves.forEach((m, i) => { if (m.t !== T.SINGLE) keep.push(i); });
        if (keep.length) {
          const sub = keep.map(i => moves[i]);
          const r = chooser(ctx, sub);
          return { chosen: keep[r.chosen] };
        }
      }
    }
    return chooser(ctx, moves);
  };
}

const RANK_LABEL = { 3:'3',4:'4',5:'5',6:'6',7:'7',8:'8',9:'9',10:'10',11:'J',12:'Q',13:'K',14:'A',15:'2',16:'小王',17:'大王' };
const TYPE_LABEL = { 0:'过牌',1:'单张',2:'对子',3:'三条',4:'三带一',5:'三带二',6:'顺子',7:'连对',8:'飞机',9:'飞机带单',10:'飞机带对',11:'四带二',12:'四带两对',13:'炸弹',14:'火箭' };
const SEAT_NAME = ['地主', '农民A', '农民B'];

function handStr(c) {
  const parts = [];
  for (let r = 17; r >= 3; r--) for (let k = 0; k < c[r]; k++) parts.push(RANK_LABEL[r]);
  return parts.join(' ');
}
function moveStr(mv) {
  if (mv.t === T.PASS) return '过牌';
  const parts = [];
  const use = [...mv.use].sort((a, b) => b[0] - a[0]);
  for (const [r, k] of use) for (let i = 0; i < k; i++) parts.push(RANK_LABEL[r]);
  return parts.join(' ') + '（' + TYPE_LABEL[mv.t] + '）';
}
function parseInput(s) {
  s = s.trim().toLowerCase();
  if (s === 'pass' || s === 'p' || s === '过' || s === '不要') return 'PASS';
  if (s === 'hint' || s === '提示') return 'HINT';
  if (s === 'quit' || s === 'q' || s === '退出') return 'QUIT';
  s = s.replace(/大王/g, 'S').replace(/小王/g, 's').replace(/10/g, 'T').replace(/[\s,，]/g, '');
  const counts = new Array(18).fill(0);
  const map = { '3':3,'4':4,'5':5,'6':6,'7':7,'8':8,'9':9,'T':10,'t':10,'J':11,'j':11,'Q':12,'q':12,'K':13,'k':13,'A':14,'a':14,'2':15,'s':16,'S':17 };
  for (const ch of s) {
    const r = map[ch];
    if (!r) return null;
    counts[r]++;
  }
  return counts;
}
function matchMove(moves, counts) {
  for (let i = 0; i < moves.length; i++) {
    const mv = moves[i];
    if (mv.t === T.PASS) continue;
    const mc = new Array(18).fill(0);
    for (const [r, k] of mv.use) mc[r] += k;
    let ok = true;
    for (let r = 3; r <= 17; r++) if (mc[r] !== counts[r]) { ok = false; break; }
    if (ok) return i;
  }
  return -1;
}

async function main() {
  const mode = (process.argv[2] || 'landlord').toLowerCase();
  const humanSeat = mode === 'farmer' ? 1 : 0;
  let champL, champFA, champFB;
  try {
    champL = ruleWrap(acChooser(loadACAgent('v4-2-ckpt.json', 'landlord', 84)));
    champFA = ruleWrap(acChooser(loadACAgent('v4-4-ckpt.json', 'farmerA', 84)));
    champFB = ruleWrap(acChooser(loadACAgent('v4-4-ckpt.json', 'farmerB', 84)));
  } catch (e) {
    console.log('找不到冠军检查点（需要 v4-2-ckpt.json 与 v4-4-ckpt.json 放在本目录）：' + e.message);
    process.exit(1);
  }
  const aiChoosers = [champL, champFA, champFB];
  const rl = readline.createInterface({ input: process.stdin, output: process.stdout });
  const lineQueue = [];
  let lineWaiter = null;
  rl.on('line', line => {
    if (lineWaiter) { const w = lineWaiter; lineWaiter = null; w(line); }
    else lineQueue.push(line);
  });
  const ask = q => {
    process.stdout.write(q);
    if (lineQueue.length) return Promise.resolve(lineQueue.shift());
    return new Promise(res => { lineWaiter = res; });
  };

  console.log('斗地主：你坐' + SEAT_NAME[humanSeat] + '，对手是冠军+规则（地主 v4-2L / 农民 v4-4F + 残局硬规则）。');
  console.log('出牌直接打牌面，如 3334、778899、10JQKA、大小王打 小王大王 或 sS；过牌打 pass；提示打 hint；退出打 quit。');

  let score = { human: 0, ai: 0 };
  for (let game = 1; ; game++) {
    const { hands, bottom } = L.deal();
    for (const r of bottom) hands[0][r]++;
    console.log('\n===== 第 ' + game + ' 局（比分 你 ' + score.human + ' : ' + score.ai + ' AI）=====');
    console.log('底牌：' + bottom.map(r => RANK_LABEL[r]).sort().join(' '));
    const played = new Int8Array(18);
    let bombsPlayed = 0, prevTrickWinner = -1;
    let cur = 0, last = null, lastPlayer = -1, passStreak = 0, turns = 0, winner = -1;
    while (turns < 600) {
      turns++;
      const hand = hands[cur];
      const moves = L.genMoves(hand, last);
      const counts = [handCount(hands[0]), handCount(hands[1]), handCount(hands[2])];
      const ctx = { hand, seat: cur, landlord: 0, counts, last, lastPlayer, played, bombsPlayed, turns, prevTrickWinner };
      let chosen;
      if (cur === humanSeat) {
        console.log('\n你的手牌（' + counts[cur] + ' 张）：' + handStr(hand));
        console.log('场上：' + (last ? SEAT_NAME[lastPlayer] + ' 的 ' + moveStr(last) : '自由领出') +
          '；剩余张数 地主 ' + counts[0] + ' / 农民A ' + counts[1] + ' / 农民B ' + counts[2]);
        for (;;) {
          const input = await ask('出牌> ');
          const parsed = parseInput(input);
          if (parsed === 'QUIT') { console.log('退出。最终比分 你 ' + score.human + ' : ' + score.ai + ' AI'); rl.close(); return; }
          if (parsed === 'HINT') {
            const sug = aiChoosers[cur](ctx, moves);
            console.log('AI 建议：' + moveStr(moves[sug.chosen]));
            continue;
          }
          if (parsed === 'PASS') {
            const pi = moves.findIndex(m => m.t === T.PASS);
            if (pi < 0) { console.log('领出时不能过牌。'); continue; }
            chosen = pi; break;
          }
          if (!parsed) { console.log('没看懂，示例：3334 / 778899 / 10JQKA / pass / hint'); continue; }
          const mi = matchMove(moves, parsed);
          if (mi < 0) { console.log('这手牌打不出去（牌型不成立、压不过上家，或你没有这些牌）。'); continue; }
          chosen = mi; break;
        }
      } else {
        chosen = aiChoosers[cur](ctx, moves).chosen;
      }
      const mv = moves[chosen];
      console.log(SEAT_NAME[cur] + (cur === humanSeat ? '（你）' : '') + '：' + moveStr(mv));
      if (mv.t === T.PASS) {
        passStreak++;
        if (passStreak >= 2) { prevTrickWinner = lastPlayer; last = null; cur = lastPlayer; passStreak = 0; continue; }
      } else {
        for (const [r, k] of mv.use) { hand[r] -= k; played[r] += k; }
        if (mv.t === T.BOMB || mv.t === T.ROCKET) bombsPlayed++;
        if (handCount(hand) === 0) { winner = cur; break; }
        last = mv; lastPlayer = cur; passStreak = 0;
      }
      cur = (cur + 1) % 3;
    }
    const humanWon = humanSeat === 0 ? winner === 0 : winner !== 0;
    if (humanWon) score.human++; else score.ai++;
    console.log('\n' + SEAT_NAME[winner] + ' 获胜。' + (humanWon ? '你赢了这一局。' : 'AI 赢了这一局。') + ' 比分 你 ' + score.human + ' : ' + score.ai + ' AI');
    const again = await ask('再来一局？(y/n) ');
    if (!/^y/i.test(again.trim())) break;
  }
  console.log('最终比分 你 ' + score.human + ' : ' + score.ai + ' AI');
  rl.close();
}
main();
