// CUDA rules engine. During play the winning bidder is rotated into role 0.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace ddz_gpu {

enum Type : unsigned char {
  PASS, SINGLE, PAIR, TRIPLE, TRIPLE1, TRIPLE2, STRAIGHT, PAIRST,
  PLANE, PLANE1, PLANE2, FOUR2, FOUR22, BOMB, ROCKET
};

// With T triple ranks and Q quad ranks, at most 20-2T-Q ranks
// can be single kickers and (20-T-Q)/2 can be pair ranks. Summing
// combinations for each type and at most T-L+1 planes of length L
// gives an upper bound of 634 across all feasible (T,Q).
constexpr int kMaxMoves = 640;
// Each of at most 54 non-pass actions is followed by at most two passes.
// The final non-pass action ends the game immediately.
constexpr int kMaxTurns = 160;
constexpr int kBidFeatures = 24;
constexpr int kBidHidden = 32;
constexpr int kBidParameters = kBidFeatures * kBidHidden + kBidHidden + 4 * kBidHidden + 4;
constexpr int kPlayParametersRaw = 98 * 128 + 30 * 128 + 128 + 128 * 128 + 128 + 128 + 1;
// Every half-precision matrix base must be aligned to 32 bytes for WMMA.
constexpr int kPlayParameters = (kPlayParametersRaw + 15) & ~15;
constexpr int kMetaFields = 9;

__host__ __device__ constexpr uint64_t card(int rank, int count) {
  return uint64_t(count) << (3 * (rank - 3));
}

struct Move {
  uint64_t cards;
  int t, rank, len, n;

  __host__ __device__ int used(int r) const { return (cards >> (3 * (r - 3))) & 7; }
  __host__ __device__ uint64_t encode() const {
    return cards | uint64_t(t) << 45 | uint64_t(rank) << 49 |
           uint64_t(len) << 54 | uint64_t(n) << 58;
  }
  __host__ __device__ static Move decode(uint64_t code) {
    return {code & ((uint64_t(1) << 45) - 1), int(code >> 45 & 15),
            int(code >> 49 & 31), int(code >> 54 & 15), int(code >> 58 & 31)};
  }
};

struct Game {
  unsigned char hand[3][18], played[18], playedBy[3][18];
  unsigned char bombsBy[3], passBy[3], playsBy[3], bombsPlayed;
  signed char prevTrickWinner, lastPlayer, winner;
  unsigned char lastT, lastRank, lastLen, lastN, hasLast;
  unsigned char cur, passStreak, turns;
};

struct Decision {
  Game game;
  uint16_t count, choice;
};

__host__ __device__ inline int handCount(const unsigned char* hand) {
  int count = 0;
  for (int r = 3; r <= 17; ++r) count += hand[r];
  return count;
}

__host__ __device__ inline bool beats(const Move& a, const Move& b) {
  if (a.t == ROCKET) return b.t != ROCKET;
  if (b.t == ROCKET) return false;
  if (a.t == BOMB && b.t != BOMB) return true;
  return a.t == b.t && a.n == b.n && a.rank > b.rank;
}

struct LegalMoves {
  uint64_t* output;
  const Move* last;
  int count = 0;

  __host__ __device__ bool accepts(int type, int rank, int size) const {
    return !last || beats({0, type, rank, 0, size}, *last);
  }

  __host__ __device__ void add(uint64_t cards, int type, int rank, int length, int size) {
    if (!accepts(type, rank, size)) return;
    if (count < kMaxMoves) output[count] = Move{cards, type, rank, length, size}.encode();
    ++count;
  }
};

// The chosen ruleset uses distinct ranks for each single wing or kicker.
// Each bit stands for one eligible rank. Enumerate every combination.
__host__ __device__ inline void attachments(LegalMoves& moves, uint64_t core,
    int type, int rank, int length, int size, unsigned ranks, int choose, int copies) {
  if (!moves.accepts(type, rank, size)) return;
  int depth = 0;
  unsigned remaining[6] = {ranks};
  uint64_t cards[6] = {core};
  while (depth >= 0) {
    unsigned options = remaining[depth];
#ifdef __CUDA_ARCH__
    const int available = __popc(options);
#else
    const int available = __builtin_popcount(options);
#endif
    if (available < choose - depth) {
      --depth;
      continue;
    }
#ifdef __CUDA_ARCH__
    int bit = __ffs(options) - 1;
#else
    int bit = __builtin_ctz(options);
#endif
    remaining[depth] = options & (options - 1);
    uint64_t next = cards[depth] | card(bit + 3, copies);
    if (depth + 1 == choose) {
      moves.add(next, type, rank, length, size);
    } else {
      ++depth;
      cards[depth] = next;
      remaining[depth] = options & (options - 1);
    }
  }
}

__host__ __device__ inline int legalMoves(const unsigned char* h, const Move* last, uint64_t* out) {
  LegalMoves moves{out, last};
  unsigned singles = 0, pairs = 0;
  for (int r = 3; r <= 17; ++r) {
    if (h[r] >= 1) {
      singles |= 1u << (r - 3);
      moves.add(card(r, 1), SINGLE, r, 1, 1);
    }
  }
  for (int r = 3; r <= 15; ++r) {
    if (h[r] >= 2) {
      pairs |= 1u << (r - 3);
      moves.add(card(r, 2), PAIR, r, 1, 2);
    }
  }
  for (int r = 3; r <= 15; ++r)
    if (h[r] >= 3) moves.add(card(r, 3), TRIPLE, r, 1, 3);
  for (int r = 3; r <= 15; ++r)
    if (h[r] == 4) moves.add(card(r, 4), BOMB, r, 1, 4);
  if (h[16] && h[17]) moves.add(card(16, 1) | card(17, 1), ROCKET, 17, 1, 2);

  for (int r = 3; r <= 15; ++r) {
    if (h[r] < 3) continue;
    unsigned others = ~(1u << (r - 3));
    attachments(moves, card(r, 3), TRIPLE1, r, 1, 4, singles & others, 1, 1);
    attachments(moves, card(r, 3), TRIPLE2, r, 1, 5, pairs & others, 1, 2);
    if (h[r] == 4) {
      attachments(moves, card(r, 4), FOUR2, r, 1, 6, singles & others, 2, 1);
      attachments(moves, card(r, 4), FOUR22, r, 1, 8, pairs & others, 2, 2);
    }
  }
  for (int copies = 1; copies <= 3; ++copies) {
    const int minLength = copies == 1 ? 5 : copies == 2 ? 3 : 2;
    const int type = copies == 1 ? STRAIGHT : copies == 2 ? PAIRST : PLANE;
    for (int start = 3; start <= 15 - minLength; ++start) {
      uint64_t core = 0;
      unsigned coreRanks = 0;
      for (int end = start; end <= 14 && h[end] >= copies; ++end) {
        core |= card(end, copies);
        coreRanks |= 1u << (end - 3);
        int len = end - start + 1;
        if (len < minLength) continue;
        moves.add(core, type, end, len, copies * len);
        if (copies == 3) {
          if (len <= 5)
            attachments(moves, core, PLANE1, end, len, len * 4, singles & ~coreRanks, len, 1);
          if (len <= 4)
            attachments(moves, core, PLANE2, end, len, len * 5, pairs & ~coreRanks, len, 2);
        }
      }
    }
  }
  if (last) {
    if (moves.count < kMaxMoves) out[moves.count] = 0;
    ++moves.count;
  }
  return moves.count;
}

__host__ __device__ inline void advance(Game& g, const Move& move) {
  ++g.turns;
  const int seat = g.cur;
  if (move.t == PASS) {
    ++g.passBy[seat];
    if (++g.passStreak == 2) {
      g.prevTrickWinner = g.lastPlayer;
      g.cur = g.lastPlayer;
      g.hasLast = 0;
      g.passStreak = 0;
      return;
    }
  } else {
    ++g.playsBy[seat];
    for (int r = 3; r <= 17; ++r) {
      int n = move.used(r);
      g.hand[seat][r] -= n;
      g.played[r] += n;
      g.playedBy[seat][r] += n;
    }
    if (move.t == BOMB || move.t == ROCKET) {
      ++g.bombsPlayed;
      ++g.bombsBy[seat];
    }
    if (!handCount(g.hand[seat])) {
      g.winner = seat;
      return;
    }
    g.lastT = move.t;
    g.lastRank = move.rank;
    g.lastLen = move.len;
    g.lastN = move.n;
    g.lastPlayer = seat;
    g.hasLast = 1;
    g.passStreak = 0;
  }
  g.cur = (seat + 1) % 3;
}

__host__ __device__ inline int settlement(const Game& g, int bid) {
  bool landlordWins = g.winner == 0;
  bool spring = landlordWins ? g.playsBy[1] + g.playsBy[2] == 0 : g.playsBy[0] == 1;
  int points = bid * (1 << (g.bombsPlayed + spring));
  return landlordWins ? points : -points;
}

#ifdef __CUDACC__
__device__ void features(const Game& g, float* xs, int xCapacity) {
  if(threadIdx.x>=98)return; int i=threadIdx.x; if(i>=xCapacity)return;
  const int seat=g.cur; int cnt[3]={handCount(g.hand[0]),handCount(g.hand[1]),handCount(g.hand[2])};
  const unsigned char* hand=g.hand[seat]; int myN=cnt[seat], nextN=cnt[(seat+1)%3], prevN=cnt[(seat+2)%3];
  int partner=seat==0?-1:(seat==1?2:1); int partnerN=partner>=0?cnt[partner]:0;
  int oppMin=seat==0?min(cnt[1],cnt[2]):cnt[0];
  auto hf=[&](int s)->int{return g.playedBy[s][14]+g.playedBy[s][15]+g.playedBy[s][16]+g.playedBy[s][17];};
  auto cf=[&](int s)->int{return g.playedBy[s][15]+g.playedBy[s][16]+g.playedBy[s][17];};
  float x=0.f; int r=3+i;
  if(i<15)x=hand[r]/4.f;
  else if(i==15)x=seat==0?1.f:0.f;
  else if(i==16)x=myN/20.f; else if(i==17)x=nextN/20.f; else if(i==18)x=prevN/20.f;
  else if(i==19)x=g.hasLast?0.f:1.f; else if(i>=20&&i<=22&&g.hasLast){
    if(i==20)x=g.lastRank/17.f;if(i==21)x=g.lastLen/12.f;if(i==22)x=(g.lastT==BOMB||g.lastT==ROCKET)?1.f:0.f;
  } else if(i==23)x=partnerN/20.f; else if(i==24)x=(partner>=0&&partnerN<=2)?1.f:0.f;
  else if(i==25)x=oppMin/20.f; else if(i==26)x=oppMin<=2?1.f:0.f; else if(i==27)x=oppMin<=5?1.f:0.f;
  else if(i==28)x=(g.hasLast&&g.lastPlayer==partner)?1.f:0.f;
  else if(i==29)x=(g.hasLast&&g.lastPlayer>=0&&g.lastPlayer!=partner&&g.lastPlayer!=seat)?1.f:0.f;
  else if(i==30)x=(g.prevTrickWinner==partner&&partner>=0)?1.f:0.f;
  else if(i==31)x=min((int)g.bombsPlayed,6)/6.f;
  else if(i==32){int u=4-hand[15]-g.played[15]+1-hand[16]-g.played[16]+1-hand[17]-g.played[17];x=max(0,u)/6.f;}
  else if(i==33){int b=0;for(int k=3;k<=15;++k)if(hand[k]==4)b++;if(hand[16]&&hand[17])b++;x=min(b,3)/3.f;}
  else if(i==34)x=min((int)g.turns + 1,60)/60.f;
  else if(i>=35&&i<=49){int k=3+i-35;x=g.played[k]/4.f;}
  else if(i>=50&&i<=64){int k=3+i-50,total=k<=15?4:1,u=max(0,total-hand[k]-g.played[k]);x=u/4.f;}
  else if(i==65){int q=0;for(int k=3;k<=15;++k){int u=max(0,4-hand[k]-g.played[k]);if(u==4)q++;}x=q/4.f;}
  else if(i==66){int u16=max(0,1-hand[16]-g.played[16]),u17=max(0,1-hand[17]-g.played[17]);x=(u16&&u17)?1.f:0.f;}
  else if(i==67){int total=0;for(int k=15;k<=17;++k){int d=k<=15?4:1;total+=max(0,d-hand[k]-g.played[k]);}x=total/6.f;}
  else if(i==68){int q=0;for(int k=3;k<=15;++k){int u=max(0,4-hand[k]-g.played[k]);if(u==4)q++;}int u16=max(0,1-hand[16]-g.played[16]),u17=max(0,1-hand[17]-g.played[17]);x=min(q+(u16&&u17?1:0),3)/3.f;}
  else if(i>=69&&i<=83)x=(g.hasLast&&i==69+g.lastT)?1.f:0.f;
  else if(i==84)x=(!g.hasLast&&oppMin==1)?1.f:0.f; else if(i==85)x=(!g.hasLast&&oppMin==2)?1.f:0.f;
  else {int nxt=(seat+1)%3,prv=(seat+2)%3;
    if(i==86)x=hf(nxt)/8.f;else if(i==87)x=hf(prv)/8.f;else if(i==88)x=min((int)g.bombsBy[nxt],3)/3.f;
    else if(i==89)x=min((int)g.bombsBy[prv],3)/3.f;else if(i==90)x=partner>=0?hf(partner)/8.f:0.f;
    else if(i==91)x=seat==0?(hf(1)+hf(2))/16.f:hf(0)/8.f;else if(i==92)x=min((int)g.passBy[nxt],10)/10.f;
    else if(i==93)x=min((int)g.passBy[prv],10)/10.f;else if(i==94)x=partner>=0?min((int)g.passBy[partner],10)/10.f:0.f;
    else if(i==95)x=cf(nxt)/6.f;else if(i==96)x=cf(prv)/6.f;
    else if(i==97)x=min((int)(seat==0?g.bombsBy[1]+g.bombsBy[2]:g.bombsBy[0]),3)/3.f;
  }
  xs[i]=x;
}

__device__ void candidateFeatures(const Move& mv,const unsigned char* hand,int myN,
    bool partnerLed,int partnerN,int oppMin,int unseenMax,float* f) {
  for(int i=0;i<30;++i)f[i]=0.f;
  bool pass=mv.t==PASS,bomb=mv.t==BOMB||mv.t==ROCKET;int breaks=0,afterB=0,afterS=0,control=0;
  if (!pass) {
    unsigned long long cards = mv.cards;
    for (int r = 3; r <= 17; ++r, cards >>= 3) {
      const int used = cards & 7;
      const int remaining = hand[r] - used;
      breaks |= used && !bomb && hand[r] == 4;
      control |= used && r >= 15;
      afterB += remaining == 4;
      afterS += remaining == 1;
    }
    afterB += hand[16] > mv.used(16) && hand[17] > mv.used(17);
  }
  f[mv.t]=1;f[15]=mv.rank/17.f;f[16]=mv.len/12.f;f[17]=mv.n/20.f;
  f[18]=(mv.n==myN&&mv.n>0)?1.f:0.f;f[19]=pass?1.f:0.f;f[20]=(!pass&&partnerLed)?1.f:0.f;
  f[21]=(pass&&partnerLed&&partnerN<=5)?1.f:0.f;f[22]=(bomb&&oppMin<=3)?1.f:0.f;
  f[23]=(!pass&&myN-mv.n==1)?1.f:0.f;f[24]=(!pass&&myN-mv.n==2)?1.f:0.f;f[25]=breaks;
  f[26]=min(afterB,3)/3.f;f[27]=min(afterS,10)/10.f;f[28]=(!pass&&mv.rank>unseenMax)?1.f:0.f;f[29]=control;
}


__device__ inline int candidates(const Game& game, uint64_t* moves) {
  Move last{0, game.lastT, game.lastRank, game.lastLen, game.lastN};
  return legalMoves(game.hand[game.cur], game.hasLast ? &last : nullptr, moves);
}

struct CandidateContext {
  int myN, partnerN, oppMin, unseenMax;
  bool partnerLed;

  __device__ explicit CandidateContext(const Game& game) {
    int seat = game.cur;
    int partner = seat == 0 ? -1 : 3 - seat;
    myN = handCount(game.hand[seat]);
    partnerN = partner < 0 ? 0 : handCount(game.hand[partner]);
    partnerLed = game.hasLast && game.lastPlayer == partner;
    oppMin = seat == 0 ? min(handCount(game.hand[1]), handCount(game.hand[2]))
                       : handCount(game.hand[0]);
    unseenMax = 0;
    for (int rank = 17; rank >= 3; --rank) {
      if (game.hand[seat][rank] + game.played[rank] < (rank < 16 ? 4 : 1)) {
        unseenMax = rank;
        break;
      }
    }
  }

  __device__ void fill(const Game& game, uint64_t encoded, float* out) const {
    candidateFeatures(Move::decode(encoded), game.hand[game.cur], myN,
                      partnerLed, partnerN, oppMin, unseenMax, out);
  }
};

#endif

} // namespace ddz_gpu
