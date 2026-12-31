#include "ddz_gpu_env.cuh"
#include <cuda_fp16.h>
#include <mma.h>

namespace ddz_gpu {
namespace {

constexpr int kThreads = 128;
constexpr int kTile = 16;
constexpr int kHidden = 128;
constexpr int kW1c = 98 * kHidden;
constexpr int kB1 = kW1c + 30 * kHidden;
constexpr int kW2 = kB1 + kHidden;
constexpr int kB2 = kW2 + kHidden * kHidden;
constexpr int kW3 = kB2 + kHidden;
constexpr int kB3 = kW3 + kHidden;

struct PlayScratch {
  uint64_t moves[kMaxMoves];
  float scores[kMaxMoves];
  float state[98];
  alignas(32) __half input[kTile * 32];
  alignas(32) __half hidden[kTile * kHidden];
  alignas(32) float output[kTile * kHidden];
};

__device__ uint64_t randomBits(uint64_t& state) {
  uint64_t x = (state += 0x9e3779b97f4a7c15ULL);
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

__device__ float uniform(uint64_t& rng) {
  return (randomBits(rng) >> 40) * 0x1p-24f;
}

__device__ int select(const float* scores, int count, float temperature, uint64_t& rng) {
  int best = 0;
  for (int i = 1; i < count; ++i) if (scores[i] > scores[best]) best = i;
  if (temperature <= 0.f || count == 1) return best;
  float sum = 0;
  for (int i = 0; i < count; ++i) sum += __expf((scores[i] - scores[best]) / temperature);
  float target = uniform(rng) * sum;
  for (int i = 0; i < count; ++i) {
    target -= __expf((scores[i] - scores[best]) / temperature);
    if (target < 0) return i;
  }
  return best;
}

__device__ void bidFeatures(const unsigned char* hand, const int* history,
                            int position, int highest, float* x) {
  float strength = 0.f;
  for (int r = 3; r <= 17; ++r) {
    x[r - 3] = hand[r] * 0.25f;
    if (r >= 14) {
      const float values[] = {0.70f, 1.55f, 2.45f, 3.65f};
      strength += values[r - 14] * hand[r];
    }
    if (hand[r] == 4) strength += 3.f;
    if (hand[r] == 3) strength += 0.30f;
  }
  if (hand[16] && hand[17]) strength += 1.0f;
  int longest = 0, run = 0;
  for (int r = 3; r <= 14; ++r) {
    run = hand[r] ? run + 1 : 0;
    longest = max(longest, run);
  }
  for (int i = 0; i < 3; ++i) {
    x[15 + i] = history[i] / 3.f;
    x[19 + i] = position == i;
  }
  x[18] = highest / 3.f;
  x[22] = strength / 16.f;
  x[23] = longest / 12.f;
}

__device__ int learnedBid(const float* net, const float* x, int highest,
                          float temperature, uint64_t& rng) {
  const float* b1 = net + kBidFeatures * kBidHidden;
  const float* w2 = b1 + kBidHidden;
  const float* b2 = w2 + 4 * kBidHidden;
  float logits[4] = {b2[0], b2[1], b2[2], b2[3]};
  for (int h = 0; h < kBidHidden; ++h) {
    float v = b1[h];
    for (int j = 0; j < kBidFeatures; ++j) v += net[h * kBidFeatures + j] * x[j];
    v = tanhf(v);
    for (int a = 0; a < 4; ++a) logits[a] += w2[a * kBidHidden + h] * v;
  }
  for (int a = 1; a <= highest; ++a) logits[a] = -1.0e30f;
  return select(logits, 4, temperature, rng);
}

__device__ int heuristicBid(float strength, int highest) {
  int bid = strength >= 8.8f ? 3 : strength >= 6.7f ? 2 : strength >= 4.6f ? 1 : 0;
  return bid > highest ? bid : 0;
}

__device__ void startGame(Game& game, uint64_t& rng, const unsigned char* fixture,
    int bidMode, const float* bidNet, float bidTemperature, int* meta,
    float* observations, int* actions) {
  game = {};
  game.prevTrickWinner = game.lastPlayer = game.winner = -1;
  unsigned char deck[54];
  if (fixture) {
    for (int i = 0; i < 54; ++i) deck[i] = fixture[i];
  } else {
    int cursor = 0;
    for (int r = 3; r <= 15; ++r)
      for (int copy = 0; copy < 4; ++copy) deck[cursor++] = r;
    deck[52] = 16;
    deck[53] = 17;
    for (int i = 53; i > 0; --i) {
      int j = randomBits(rng) % (i + 1);
      unsigned char tmp = deck[j];
      deck[j] = deck[i];
      deck[i] = tmp;
    }
  }
  unsigned char hands[3][18] = {};
  for (int i = 0; i < 51; ++i) ++hands[i % 3][deck[i]];
  int start = randomBits(rng) % 3;
  int bidSeat = randomBits(rng) % 3;
  int best = 0, landlord = -1;
  int history[3] = {-1, -1, -1};
  for (int pos = 0; pos < 3; ++pos) {
    int seat = (start + pos) % 3;
    if (actions) actions[seat] = -1;
  }
  for (int pos = 0; pos < 3; ++pos) {
    const int seat = (start + pos) % 3;
    float x[kBidFeatures];
    bidFeatures(hands[seat], history, pos, best, x);
    bool learn = bidMode == 2 || (bidMode == 1 && seat == bidSeat);
    int bid = heuristicBid(x[22] * 16.f, best);
    if (learn) {
      bid = learnedBid(bidNet, x, best, bidTemperature, rng);
    } else if (bidMode == 3 && seat == bidSeat) {
      int draw = randomBits(rng) % (4 - best);
      bid = draw ? best + draw : 0;
    }
    if (actions) {
      actions[seat] = bid;
      for (int j = 0; j < kBidFeatures; ++j) observations[seat * kBidFeatures + j] = x[j];
    }
    history[pos] = bid;
    if (bid) {
      landlord = seat;
      best = bid;
      if (bid == 3) break;
    }
  }
  meta[0] = landlord;
  meta[1] = -1;
  meta[2] = best;
  meta[3] = 0;
  meta[4] = 0;
  meta[5] = bidSeat;
  meta[6] = 0;
  meta[7] = 0;
  meta[8] = start;
  if (landlord < 0) return;
  for (int role = 0; role < 3; ++role)
    for (int r = 3; r <= 17; ++r) game.hand[role][r] = hands[(landlord + role) % 3][r];
  for (int i = 51; i < 54; ++i) ++game.hand[0][deck[i]];
}

// Tensor Core tiles score up to 16 legal candidates together. All arithmetic
// except matrix inputs and the intermediate activation stays in float32.
template <int Depth>
__device__ void matrixTile(const __half* a, const __half* b, float* out) {
  namespace wmma = nvcuda::wmma;
  const int warp = threadIdx.x / 32;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> accum[2];
  wmma::fill_fragment(accum[0], 0.f);
  wmma::fill_fragment(accum[1], 0.f);
  for (int k = 0; k < Depth; k += 16) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> x;
    wmma::load_matrix_sync(x, a + k, Depth);
    for (int tile = 0; tile < 2; ++tile) {
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> w;
      wmma::load_matrix_sync(w, b + k * kHidden + warp * 32 + tile * 16, kHidden);
      wmma::mma_sync(accum[tile], x, w, accum[tile]);
    }
  }
  for (int tile = 0; tile < 2; ++tile)
    wmma::store_matrix_sync(out + warp * 32 + tile * 16, accum[tile], kHidden, wmma::mem_row_major);
}

__device__ void scoreMoves(const Game& game, PlayScratch& s, const __half* net, int count) {
  int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  features(game, s.state, 98);
  __syncthreads();
  float pre = __half2float(net[kB1 + tid]);
  for (int i = 0; i < 98; ++i) {
    if (s.state[i]) pre += s.state[i] * __half2float(net[i * kHidden + tid]);
  }
  float b2 = __half2float(net[kB2 + tid]);
  float w3 = __half2float(net[kW3 + tid]);
  const CandidateContext context(game);
  // The two zero input columns need no extra weight storage. The first
  // layer reads b1 and the next row, multiplying both by zero.
  for (int base = 0; base < count; base += kTile) {
    if (tid < kTile) {
      float x[30];
      if (base + tid < count) context.fill(game, s.moves[base + tid], x);
      else for (float& f : x) f = 0.f;
      for (int i = 0; i < 30; ++i) s.input[tid * 32 + i] = __float2half(x[i]);
      s.input[tid * 32 + 30] = s.input[tid * 32 + 31] = __float2half(0.f);
    }
    __syncthreads();
    matrixTile<32>(s.input, net + kW1c, s.output);
    __syncthreads();
    for (int i = 0; i < kTile; ++i)
      s.hidden[i * kHidden + tid] = __float2half(tanhf(s.output[i * kHidden + tid] + pre));
    __syncthreads();
    matrixTile<128>(s.hidden, net + kW2, s.output);
    __syncthreads();
    for (int candidate = warp; candidate < min(kTile, count - base); candidate += 4) {
      float sum = 0.f;
      for (int h = lane; h < kHidden; h += 32) {
        float bias = h == tid ? b2 : __half2float(net[kB2 + h]);
        float weight = h == tid ? w3 : __half2float(net[kW3 + h]);
        sum += tanhf(s.output[candidate * kHidden + h] + bias) * weight;
      }
      for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
      if (lane == 0) s.scores[base + candidate] = sum + __half2float(net[kB3]);
    }
    __syncthreads();
  }
}

__global__ void rolloutKernel(const __half* players, const float* bidder, uint64_t seed,
    uint64_t first, int roleMode, int bidMode, float playTemp, float bidTemp, const unsigned char* fixtures,
    Decision* trace, int32_t* counts, int* meta, float* bidInputs, int* bidActions,
    uint64_t* moveLog) {
  __shared__ Game game;
  __shared__ PlayScratch scratch;
  __shared__ int count, recorded, learner, finished;
  const int id = blockIdx.x;
  int* info = meta + id * kMetaFields;
  uint64_t rng = seed ^ ((first + id + 1) * 0xd2b74407b1ce6e93ULL);
  if (threadIdx.x == 0) {
    startGame(game, rng, fixtures ? fixtures + id * 54 : nullptr, bidMode, bidder, bidTemp, info,
              bidInputs ? bidInputs + id * 3 * kBidFeatures : nullptr,
              bidActions ? bidActions + id * 3 : nullptr);
    learner = roleMode == 3 ? (first + id) % 3 : roleMode;
    recorded = 0;
  }
  __syncthreads();
  while (true) {
    if (threadIdx.x == 0) {
      finished = info[0] < 0 || game.winner >= 0 || game.turns >= kMaxTurns;
      if (!finished) {
        count = candidates(game, scratch.moves);
        finished = count <= 0 || count > kMaxMoves;
      }
    }
    __syncthreads();
    if (finished) break;
    int role = game.cur;
    if (count > 1) {
      int policy = role + (role == learner ? 3 : 0);
      scoreMoves(game, scratch, players + policy * kPlayParameters, count);
    }
    if (threadIdx.x == 0) {
      int choice = count == 1 ? 0 : select(scratch.scores, count, role == learner ? playTemp : 0.f, rng);
      if (trace && role == learner) {
        size_t row = size_t(id) * kMaxTurns + recorded++;
        trace[row] = {game, uint16_t(count), uint16_t(choice)};
        counts[row] = count;
      }
      if (moveLog) moveLog[size_t(id) * kMaxTurns + game.turns] = scratch.moves[choice];
      advance(game, Move::decode(scratch.moves[choice]));
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const int landlord = info[0];
    info[1] = game.winner;
    info[2] = game.winner < 0 && landlord >= 0 ? -1 : info[2];
    info[3] = game.turns;
    info[4] = game.winner < 0 ? 0 : settlement(game, info[2]);
    info[6] = recorded;
    info[7] = learner;
  }
}

__global__ void unpackKernel(const Decision* trace, const int64_t* rows, const int64_t* offsets,
    float* states, float* candidatesOut, int64_t* chosen, float* targets, const int* meta,
    float gamma) {
  __shared__ uint64_t moves[kMaxMoves];
  const int id = blockIdx.x;
  const int64_t index = rows[id];
  const Decision& d = trace[index];
  const int gameId = index / kMaxTurns;
  const int* info = meta + gameId * kMetaFields;
  const int tid = threadIdx.x;
  if (tid == 0) {
    candidates(d.game, moves);
    chosen[id] = d.choice;
    float sign = (info[1] == 0) == (d.game.cur == 0) ? 1.f : -1.f;
    targets[id] = sign * powf(gamma, info[6] - 1 - index % kMaxTurns);
  }
  features(d.game, states + id * 98, 98);
  __syncthreads();
  const CandidateContext context(d.game);
  for (int i = tid; i < d.count; i += kThreads)
    context.fill(d.game, moves[i], candidatesOut + (offsets[id] + i) * 30);
}

} // namespace

void launchRollout(const __half* players, const float* bidder, uint64_t seed, uint64_t first,
    int games, int roleMode, int bidMode, float playTemp, float bidTemp, const unsigned char* fixtures,
    unsigned char* trace, int32_t* counts, int* meta, float* bidInputs, int* bidActions,
    int64_t* moveLog, cudaStream_t stream) {
  rolloutKernel<<<games, kThreads, 0, stream>>>(players, bidder, seed, first, roleMode, bidMode,
      playTemp, bidTemp, fixtures, reinterpret_cast<Decision*>(trace), counts, meta, bidInputs,
      bidActions, reinterpret_cast<uint64_t*>(moveLog));
}

void launchUnpack(const unsigned char* trace, const int64_t* rows, const int64_t* offsets,
    int count, float* states, float* candidatesOut, int64_t* chosen, float* targets,
    const int* meta, float gamma, cudaStream_t stream) {
  unpackKernel<<<count, kThreads, 0, stream>>>(reinterpret_cast<const Decision*>(trace),
      rows, offsets, states, candidatesOut, chosen, targets, meta, gamma);
}

} // namespace ddz_gpu
