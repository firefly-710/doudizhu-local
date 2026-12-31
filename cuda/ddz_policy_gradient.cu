// Segmented policy loss gradient over each decision's legal candidates.
#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr int kWarp = 32;
constexpr int kThreads = 128;
constexpr unsigned kAllLanes = 0xffffffffu;

__device__ float warp_sum(float value) {
  for (int delta = kWarp / 2; delta; delta /= 2) {
    value += __shfl_down_sync(kAllLanes, value, delta);
  }
  return __shfl_sync(kAllLanes, value, 0);
}

__device__ float warp_max(float value) {
  for (int delta = kWarp / 2; delta; delta /= 2) {
    value = fmaxf(value, __shfl_down_sync(kAllLanes, value, delta));
  }
  return __shfl_sync(kAllLanes, value, 0);
}

__device__ float max_score(const float* scores, int count, int lane) {
  float maximum = -__int_as_float(0x7f800000);
  for (int i = lane; i < count; i += kWarp) maximum = fmaxf(maximum, scores[i]);
  return warp_max(maximum);
}

__global__ void packed_policy_gradient(const float* scores, const int32_t* offsets,
                                       const int64_t* choices, const float* advantage,
                                       float* gradient, int rows, float inv_temp, float entropy) {
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) / kWarp;
  if (row >= rows) return;
  const int lane = threadIdx.x % kWarp;
  const int count = offsets[row + 1] - offsets[row];
  const float* logits = scores + offsets[row];
  float* output = gradient + offsets[row];
  if (count == 1) {
    if (lane == 0) output[0] = 0.f;
    return;
  }

  const float maximum = max_score(logits, count, lane);
  float sum = 0.f;
  float weighted_logit = 0.f;
  for (int i = lane; i < count; i += kWarp) {
    const float logit = (logits[i] - maximum) * inv_temp;
    const float weight = __expf(logit);
    sum += weight;
    weighted_logit += weight * logit;
  }
  const float inv_sum = 1.f / warp_sum(sum);
  const float mean_logit = warp_sum(weighted_logit) * inv_sum;
  for (int i = lane; i < count; i += kWarp) {
    const float logit = (logits[i] - maximum) * inv_temp;
    const float p = __expf(logit) * inv_sum;
    // log(p) + H(p) is the logit minus the probability-weighted mean logit.
    output[i] = advantage[row] * (p - (i == choices[row]))
                + entropy * p * (logit - mean_logit);
  }
}

} // namespace

void launch_policy_gradient(const float* scores, const int32_t* offsets, const int64_t* choices,
                            const float* advantage, float* gradient, int rows, float temp,
                            float entropy, cudaStream_t stream) {
  const int warps_per_block = kThreads / kWarp;
  const int blocks = (rows + warps_per_block - 1) / warps_per_block;
  packed_policy_gradient<<<blocks, kThreads, 0, stream>>>(
      scores, offsets, choices, advantage, gradient, rows, 1.f / temp, entropy);
}
