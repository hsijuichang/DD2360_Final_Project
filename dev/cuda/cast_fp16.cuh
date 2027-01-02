#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>

// Forward linear layers: X[M,K], W[N,K] -> two temporary half arrays.
// Inputs and outputs must not overlap. No allocation or synchronization on the hot path.
namespace gpt2_cast {

enum class Mode { Scalar, Vectorized };

static __global__ void cast_fp16_kernel1(half* dst, const float* src, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

static __global__ void cast_fp16_kernel2(half* dst, const float* src, size_t n) {
    const size_t pair = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pair < n / 2) {
        const float2 xy = reinterpret_cast<const float2*>(src)[pair];
        reinterpret_cast<half2*>(dst)[pair] = __float22half2_rn(xy);
    } else if ((n & 1) && pair == n / 2) {
        dst[n - 1] = __float2half_rn(src[n - 1]);
    }
}

// Unaligned subviews of otherwise aligned tensors can still use the scalar path.
inline cudaError_t cast_fp16(half* dst, const float* src, size_t n,
                             Mode mode = Mode::Vectorized, int threads = 256,
                             cudaStream_t stream = nullptr) {
    if (threads <= 0 || threads > 1024 ||
        (mode != Mode::Scalar && mode != Mode::Vectorized)) return cudaErrorInvalidValue;
    if (!n) return cudaSuccess;
    if (!dst || !src || n > SIZE_MAX / sizeof(float)) return cudaErrorInvalidValue;
    const bool vec = mode == Mode::Vectorized &&
                     reinterpret_cast<uintptr_t>(src) % alignof(float2) == 0 &&
                     reinterpret_cast<uintptr_t>(dst) % alignof(half2) == 0;
    const size_t work = vec ? (n + 1) / 2 : n;
    const size_t blocks = 1 + (work - 1) / threads;
    if (blocks > 2147483647u) return cudaErrorInvalidConfiguration;
    if (vec) cast_fp16_kernel2<<<static_cast<unsigned>(blocks), threads, 0, stream>>>(dst, src, n);
    else     cast_fp16_kernel1<<<static_cast<unsigned>(blocks), threads, 0, stream>>>(dst, src, n);
    return cudaGetLastError();
}

// One workspace per ordered stream of cast -> GEMM -> cast. Keep it alive
// until the final consumer has finished. Capacities are in elements, not bytes.
struct CastWorkspace {
    half* input = nullptr;
    half* weight = nullptr;
    size_t input_capacity = 0;
    size_t weight_capacity = 0;

    CastWorkspace() = default;
    CastWorkspace(const CastWorkspace&) = delete;
    CastWorkspace& operator=(const CastWorkspace&) = delete;
};

inline cudaError_t cast_workspace_init(CastWorkspace& ws, size_t inputs, size_t weights) {
    if (!inputs || !weights || ws.input || ws.weight ||
        inputs > SIZE_MAX / sizeof(half) || weights > SIZE_MAX / sizeof(half))
        return cudaErrorInvalidValue;
    cudaError_t err = cudaMalloc(&ws.input, inputs * sizeof(half));
    if (err != cudaSuccess) return err;
    err = cudaMalloc(&ws.weight, weights * sizeof(half));
    if (err != cudaSuccess) {
        cudaFree(ws.input);
        ws.input = nullptr;
        return err;
    }
    ws.input_capacity = inputs;
    ws.weight_capacity = weights;
    return cudaSuccess;
}

inline cudaError_t cast_workspace_free(CastWorkspace& ws) {
    const cudaError_t x = ws.input ? cudaFree(ws.input) : cudaSuccess;
    const cudaError_t w = ws.weight ? cudaFree(ws.weight) : cudaSuccess;
    ws.input = ws.weight = nullptr;
    ws.input_capacity = ws.weight_capacity = 0;
    return x != cudaSuccess ? x : w;
}

// Reuse storage only. Even unchanged FP32 addresses can contain new values
// after the previous layer or optimizer update. Enqueue both conversions every time.
inline cudaError_t cast_matmul_inputs(CastWorkspace& ws, const float* x, const float* w,
                                      size_t M, size_t N, size_t K,
                                      Mode mode = Mode::Vectorized, int threads = 256,
                                      cudaStream_t stream = nullptr) {
    if (!x || !w || !M || !N || !K || !ws.input || !ws.weight ||
        M > ws.input_capacity / K || N > ws.weight_capacity / K) return cudaErrorInvalidValue;
    cudaError_t err = cast_fp16(ws.input, x, M * K, mode, threads, stream);
    if (err != cudaSuccess) return err;
    return cast_fp16(ws.weight, w, N * K, mode, threads, stream);
}

} // namespace gpt2_cast
