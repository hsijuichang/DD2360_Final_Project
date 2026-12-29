/*
Kernels for gelu forward pass: FP32 vs FP16 vs half2.

Compile and run (from repo root, on Colab):
./sync.sh "nvcc -O3 --use_fast_math -arch=sm_75 -lcublas -lcublasLt gelu_forward_half2.cu -o g && ./g"

./g      runs kernels 1-4
./g 3    runs kernel 3 only

version 1 is FP32, one element per thread
version 2 is FP32 with Packed128 (4 floats per thread)
version 3 is FP16 storage, FP32 math, one half per thread
version 4 is FP16 storage, FP32 math, one half2 (2 elements) per thread
*/

#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

// no ENABLE_BF16, so floatX = float
#include "common.h"

// ----------------------------------------------------------------------------
// GELU formula, shared by the CPU reference and all kernels

#define GELU_SCALING_FACTOR sqrtf(2.0f / M_PI)

__host__ __device__ inline float gelu_f(float x) {
    float cube = 0.044715f * x * x * x;
    return 0.5f * x * (1.0f + tanhf(GELU_SCALING_FACTOR * (x + cube)));
}

// ----------------------------------------------------------------------------
// CPU reference and error reporting

void gelu_forward_cpu(float* out, const float* inp, int N) {
    for (int i = 0; i < N; i++) {
        out[i] = gelu_f(inp[i]);
    }
}

// compare a device result (float or half) against the FP32 CPU reference
template<class D>
void report_error(const D* d_out, const float* ref, int N, const char* name) {
    D* h = (D*)malloc(N * sizeof(D));
    cudaCheck(cudaMemcpy(h, d_out, N * sizeof(D), cudaMemcpyDeviceToHost));

    float max_abs = 0.0f, max_rel = 0.0f;
    double sum_sq = 0.0;   // double to avoid accumulation error
    for (int i = 0; i < N; i++) {
        float g   = (float)h[i];
        float err = fabsf(g - ref[i]);
        max_abs = fmaxf(max_abs, err);
        max_rel = fmaxf(max_rel, err / (fabsf(ref[i]) + 1e-6f));   // eps avoids division by 0
        sum_sq += err * err;
    }
    printf("%-10s | error              | max_abs %.3e | max_rel %.3e | rms %.3e\n",
           name, max_abs, max_rel, sqrt(sum_sq / N));
    free(h);
}

// ----------------------------------------------------------------------------
// GPU kernels

__global__ void gelu_forward_kernel1(float* out, const float* inp, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        out[i] = gelu_f(inp[i]);
    }
}

__global__ void gelu_forward_kernel2(float* out, const float* inp, int N) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * x128::size;
    if (i < N) {
        x128 packed_inp = load128cs(inp + i); // 128-bit load
        x128 packed_out;
        for (int k = 0; k < x128::size; ++k) {
            packed_out[k] = gelu_f(packed_inp[k]);
        }
        store128(out + i, packed_out);
    }
}

__global__ void gelu_forward_kernel3(half* out, const half* inp, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float x = __half2float(inp[i]);
        out[i] = __float2half(gelu_f(x));
    }
}

__global__ void gelu_forward_kernel4(half2* out, const half2* inp, int N2) {   // N2 = number of half2
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N2) {
        float2 x = __half22float2(inp[i]);       // 32-bit load, 2 elements
        float2 y;
        y.x = gelu_f(x.x);
        y.y = gelu_f(x.y);
        out[i] = __float22half2_rn(y);           // round to nearest
    }
}

// ----------------------------------------------------------------------------
// kernel launchers

void gelu_forward1(float* out, const float* inp, int N, int block_size) {
    const int grid_size = ceil_div(N, block_size);
    gelu_forward_kernel1<<<grid_size, block_size>>>(out, inp, N);
    cudaCheck(cudaGetLastError());
}

void gelu_forward2(float* out, const float* inp, int N, int block_size) {
    assert(N % x128::size == 0);
    const int grid_size = ceil_div(N, block_size * x128::size);
    gelu_forward_kernel2<<<grid_size, block_size>>>(out, inp, N);
    cudaCheck(cudaGetLastError());
}

void gelu_forward3(half* out, const half* inp, int N, int block_size) {
    const int grid_size = ceil_div(N, block_size);
    gelu_forward_kernel3<<<grid_size, block_size>>>(out, inp, N);
    cudaCheck(cudaGetLastError());
}

void gelu_forward4(half* out, const half* inp, int N, int block_size) {
    assert(N % 2 == 0);
    int N2 = N / 2;
    const int grid_size = ceil_div(N2, block_size);
    // view the same buffer as half2, no data is moved
    gelu_forward_kernel4<<<grid_size, block_size>>>(
        reinterpret_cast<half2*>(out), reinterpret_cast<const half2*>(inp), N2);
    cudaCheck(cudaGetLastError());
}

// ----------------------------------------------------------------------------
// kernel version dispatch

// device buffers: k1-k2 use the float ones, k3-k4 use the half ones
struct Buffers {
    float* inp_f;
    float* out_f;
    half*  inp_h;
    half*  out_h;
};

const int NUM_KERNELS = 4;
const char* KERNEL_NAMES[NUM_KERNELS + 1] = {"", "k1 fp32", "k2 fp32x4", "k3 fp16", "k4 half2"};

bool is_fp16(int kernel_num) { return kernel_num >= 3; }

void gelu_forward(int kernel_num, Buffers b, int N, int block_size) {
    switch (kernel_num) {
        case 1: gelu_forward1(b.out_f, b.inp_f, N, block_size); break;
        case 2: gelu_forward2(b.out_f, b.inp_f, N, block_size); break;
        case 3: gelu_forward3(b.out_h, b.inp_h, N, block_size); break;
        case 4: gelu_forward4(b.out_h, b.inp_h, N, block_size); break;
        default:
            printf("Invalid kernel number %d\n", kernel_num);
            exit(1);
    }
}

// check error, then benchmark across block sizes
void run_kernel(int kernel_num, Buffers b, const float* ref, int N) {
    const char* name = KERNEL_NAMES[kernel_num];

    // clear outputs so a broken kernel cannot reuse a previous result
    cudaCheck(cudaMemset(b.out_f, 0, N * sizeof(float)));
    cudaCheck(cudaMemset(b.out_h, 0, N * sizeof(half)));
    gelu_forward(kernel_num, b, N, 256);
    cudaCheck(cudaDeviceSynchronize());
    if (is_fp16(kernel_num)) {
        report_error(b.out_h, ref, N, name);
    } else {
        report_error(b.out_f, ref, N, name);
    }

    // 1 read + 1 write per element
    size_t elem_bytes = is_fp16(kernel_num) ? sizeof(half) : sizeof(float);
    long total_bytes = (long)N * 2 * elem_bytes;

    int block_sizes[] = {32, 64, 128, 256, 512, 1024};
    int num_block_sizes = 6;
    float best_time = 1e9f;
    int best_block = 0;
    for (int j = 0; j < num_block_sizes; j++) {
        int block_size = block_sizes[j];
        float t = benchmark_kernel(1000, gelu_forward, kernel_num, b, N, block_size);
        printf("%-10s | block %4d         | time %.4f ms | bandwidth %6.2f GB/s\n",
               name, block_size, t, total_bytes / t / 1e6);
        if (t < best_time) {
            best_time = t;
            best_block = block_size;
        }
    }
    printf("%-10s | BEST block %4d    | time %.4f ms | bandwidth %6.2f GB/s\n\n",
           name, best_block, best_time, total_bytes / best_time / 1e6);
}

// ----------------------------------------------------------------------------

int main(int argc, const char **argv) {
    setup_main();

    int B = 8;
    int T = 1024;
    int C = 768;
    int N = B * T * C;

    // create host memory of random numbers and the reference output
    float* inp = make_random_float(N);
    float* ref = (float*)malloc(N * sizeof(float));
    gelu_forward_cpu(ref, inp, N);

    // move to GPU, as both float and half
    Buffers b;
    cudaCheck(cudaMalloc(&b.inp_f, N * sizeof(float)));
    cudaCheck(cudaMalloc(&b.out_f, N * sizeof(float)));
    cudaCheck(cudaMalloc(&b.inp_h, N * sizeof(half)));
    cudaCheck(cudaMalloc(&b.out_h, N * sizeof(half)));
    cudaCheck(cudaMemcpy(b.inp_f, inp, N * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(memcpy_convert(b.inp_h, inp, N));

    printf("GELU forward | N = %d (B=%d, T=%d, C=%d)\n\n", N, B, T, C);

    if (argc > 1) {
        int kernel_num = atoi(argv[1]);
        if (kernel_num < 1 || kernel_num > NUM_KERNELS) {
            printf("Invalid kernel number %d (1-%d)\n", kernel_num, NUM_KERNELS);
            exit(1);
        }
        run_kernel(kernel_num, b, ref, N);
    } else {
        for (int k = 1; k <= NUM_KERNELS; k++) {
            run_kernel(k, b, ref, N);
        }
    }

    free(inp);
    free(ref);
    cudaCheck(cudaFree(b.inp_f));
    cudaCheck(cudaFree(b.out_f));
    cudaCheck(cudaFree(b.inp_h));
    cudaCheck(cudaFree(b.out_h));
    return 0;
}
