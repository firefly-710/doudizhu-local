#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include "ddz_gpu_env.cuh"

namespace ddz_gpu {
void launchRollout(const __half*, const float*, uint64_t, uint64_t, int, int, int, float, float,
    const unsigned char*, unsigned char*, int32_t*, int*, float*, int*, int64_t*, cudaStream_t);
void launchUnpack(const unsigned char*, const int64_t*, const int64_t*, int, float*, float*,
    int64_t*, float*, const int*, float, cudaStream_t);

std::vector<torch::Tensor> rollout(torch::Tensor policies, torch::Tensor bidder, uint64_t seed,
    uint64_t first, int games, int role, int bidMode, double playTemp, double bidTemp,
    bool recordPlay, bool recordBid, torch::Tensor fixture, bool logMoves) {
  TORCH_CHECK(policies.is_cuda() && policies.is_contiguous() && policies.scalar_type() == torch::kHalf
      && policies.numel() == 6 * kPlayParameters, "Expected six contiguous CUDA half play policies");
  TORCH_CHECK(bidMode >= 0 && bidMode <= 3 && role >= -1 && role <= 3 && games > 0
      && games <= 65536, "Invalid rollout configuration");
  auto valid = [&](const torch::Tensor& tensor, torch::ScalarType dtype) {
    return tensor.device() == policies.device() && tensor.is_contiguous() && tensor.scalar_type() == dtype;
  };
  TORCH_CHECK((bidMode == 0 || bidMode == 3) || (valid(bidder, torch::kFloat32) && bidder.numel() == kBidParameters),
      "Invalid bid parameters");
  TORCH_CHECK(!fixture.numel() || (valid(fixture, torch::kUInt8) && fixture.numel() == games * 54),
      "Invalid deck fixture");
  const c10::cuda::CUDAGuard guard(policies.device());
  auto options = policies.options();
  auto meta = torch::empty({games, kMetaFields}, options.dtype(torch::kInt32));
  auto trace = torch::empty({recordPlay ? games : 0, kMaxTurns, int64_t(sizeof(Decision))}, options.dtype(torch::kUInt8));
  auto counts = torch::zeros({recordPlay ? games : 0, kMaxTurns}, options.dtype(torch::kInt32));
  auto bids = torch::empty({recordBid ? games : 0, 3, kBidFeatures}, options.dtype(torch::kFloat32));
  auto actions = torch::empty({recordBid ? games : 0, 3}, options.dtype(torch::kInt32));
  auto moves = torch::zeros({logMoves ? games : 0, kMaxTurns}, options.dtype(torch::kInt64));
  launchRollout(reinterpret_cast<const __half*>(policies.data_ptr<at::Half>()),
      bidMode == 1 || bidMode == 2 ? bidder.data_ptr<float>() : nullptr, seed, first, games, role, bidMode,
      playTemp, bidTemp, fixture.numel() ? fixture.data_ptr<unsigned char>() : nullptr,
      recordPlay ? trace.data_ptr<unsigned char>() : nullptr, recordPlay ? counts.data_ptr<int32_t>() : nullptr,
      meta.data_ptr<int>(), recordBid ? bids.data_ptr<float>() : nullptr,
      recordBid ? actions.data_ptr<int>() : nullptr, logMoves ? moves.data_ptr<int64_t>() : nullptr,
      c10::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {meta, trace, counts, bids, actions, moves};
}

std::vector<torch::Tensor> unpack(torch::Tensor trace, torch::Tensor meta, torch::Tensor rows,
    torch::Tensor offsets, int64_t numCandidates, double gamma) {
  TORCH_CHECK(trace.is_cuda() && meta.device() == trace.device() && rows.device() == trace.device()
      && offsets.device() == trace.device(), "Expected CUDA tensors on the same device");
  TORCH_CHECK(trace.is_contiguous() && meta.is_contiguous() && rows.is_contiguous()
      && offsets.is_contiguous() && rows.numel() > 0 && offsets.numel() == rows.numel() + 1,
      "Invalid trajectory layout");
  const c10::cuda::CUDAGuard guard(trace.device());
  auto options = trace.options().dtype(torch::kFloat32);
  auto states = torch::empty({rows.numel(), 98}, options);
  auto candidates = torch::empty({numCandidates, 30}, options);
  auto chosen = torch::empty({rows.numel()}, options.dtype(torch::kInt64));
  auto targets = torch::empty({rows.numel()}, options);
  launchUnpack(trace.data_ptr<unsigned char>(), rows.data_ptr<int64_t>(), offsets.data_ptr<int64_t>(),
      rows.numel(), states.data_ptr<float>(), candidates.data_ptr<float>(), chosen.data_ptr<int64_t>(),
      targets.data_ptr<float>(), meta.data_ptr<int>(), gamma, c10::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {states, candidates, chosen, targets};
}
} // namespace ddz_gpu

void launch_policy_gradient(const float*, const int32_t*, const int64_t*, const float*,
    float*, int, float, float, cudaStream_t);

torch::Tensor policyGradient(torch::Tensor scores, torch::Tensor offsets, torch::Tensor chosen,
    torch::Tensor advantage, double temperature, double entropy) {
  const c10::cuda::CUDAGuard guard(scores.device());
  auto gradient = torch::empty_like(scores);
  launch_policy_gradient(scores.data_ptr<float>(), offsets.data_ptr<int32_t>(), chosen.data_ptr<int64_t>(),
      advantage.data_ptr<float>(), gradient.data_ptr<float>(), chosen.numel(), temperature, entropy,
      c10::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return gradient;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rollout", &ddz_gpu::rollout);
  m.def("unpack", &ddz_gpu::unpack);
  m.def("policy_gradient", &policyGradient);
  m.attr("max_turns") = ddz_gpu::kMaxTurns;
  m.attr("bid_features") = ddz_gpu::kBidFeatures;
}
