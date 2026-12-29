/*
Kernels for residual forward pass.

Compile example:
nvcc -O3 --use_fast_math -lcublas -lcublasLt residual_forward.cu -o residual_forward

version 1 is naive port from CPU code to kernel
./residual_forward 1
version 2 packs input into 128 bit memory reads
./residual_forward 2
*/

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

// #define ENABLE_BF16
#include "common.h"

#include <assert.h>
// ----------------------------------------------------------------------------
// CPU code reference lol

void residual_forward_cpu(float* out, const float* inp1, const float* inp2, int N) {
    for (int i = 0; i < N; i++) {
        out[i] = inp1[i] + inp2[i];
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

// elementwise ops are nice and ez
__global__ void residual_forward_kernel1(floatX* out, const floatX* inp1, const floatX* inp2, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        out[idx] = (floatX)((float)inp1[idx] + (float)inp2[idx]);
    }
}

__global__ void residual_forward_kernel2(floatX* out, const floatX* inp1, const floatX* inp2, int N) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * x128::size;
    if (idx < N) {
        x128 packed_out;
        x128 packed_inp1 = load128cs(inp1 + idx);
        x128 packed_inp2 = load128cs(inp2 + idx);
        for (int k = 0; k < packed_inp1.size; ++k)
        {
            packed_out[k] = (floatX)((float)packed_inp1[k] + (float)packed_inp2[k]);
        }
        store128(out + idx, packed_out);
    }
}

__global__ void residual_forward_kernel3(half* out, const half* inp1, const half* inp2, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        out[idx] = (half)((float)inp1[idx] + (float)inp2[idx]);
    }
}

__global__ void residual_forward_kernel4(half2* out, const half2* inp1, const half2* inp2, int N2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N2) {
        out[idx] = __hadd2(inp1[idx], inp2[idx]);   // add two half2 directly
    }
}

// ----------------------------------------------------------------------------
// kernel launcher

void residual_forward1(floatX* out, const floatX* inp1, const floatX* inp2, int N, const int block_size) {
    const int grid_size = ceil_div(N, block_size);
    residual_forward_kernel1<<<grid_size, block_size>>>(out, inp1, inp2, N);
    cudaCheck(cudaGetLastError());
}

void residual_forward2(floatX* out, const floatX* inp1, const floatX* inp2, int N, const int block_size) {
    const int grid_size = ceil_div(N, (int)(block_size * x128::size));
    residual_forward_kernel2<<<grid_size, block_size>>>(out, inp1, inp2, N);
    cudaCheck(cudaGetLastError());
}

void residual_forward3(half* out, const half* inp1, const half* inp2, int N, const int block_size) {
    const int grid_size = ceil_div(N, block_size);
    residual_forward_kernel3<<<grid_size, block_size>>>(out, inp1, inp2, N);
    cudaCheck(cudaGetLastError());
}

void residual_forward4(half* out, const half* inp1, const half* inp2, int N, const int block_size) {
    assert(N % 2 == 0);
    int N2 = N / 2;
    const int grid_size = ceil_div(N2, block_size);
    residual_forward_kernel4<<<grid_size, block_size>>>(
        reinterpret_cast<half2*>(out),
        reinterpret_cast<const half2*>(inp1),
        reinterpret_cast<const half2*>(inp2), N2);
    cudaCheck(cudaGetLastError());
}

struct Buffers {
    float* inp1_f; float* inp2_f; float* out_f;
    half*  inp1_h; half*  inp2_h; half*  out_h;
};

// kernel version dispatch
void residual_forward(int kernel_num, Buffers b, int N, int block_size) {
    switch (kernel_num) {
        case 1: residual_forward1(b.out_f, b.inp1_f, b.inp2_f, N, block_size); break;
        case 2: residual_forward2(b.out_f, b.inp1_f, b.inp2_f, N, block_size); break;
        case 3: residual_forward3(b.out_h, b.inp1_h, b.inp2_h, N, block_size); break;
        case 4: residual_forward4(b.out_h, b.inp1_h, b.inp2_h, N, block_size); break;
        default:
            printf("Invalid kernel number\n");
            exit(1);
    }
}

// ----------------------------------------------------------------------------

const int NUM_KERNELS = 4;
const char* KERNEL_NAMES[NUM_KERNELS + 1] = {"", "k1 fp32", "k2 fp32x4", "k3 fp16", "k4 half2"};

bool is_fp16(int kernel_num) { return kernel_num >= 3; }

void run_kernel(int kernel_num, Buffers b, const float* ref, int N) {
    const char* name = KERNEL_NAMES[kernel_num];

    // first check the correctness of the kernel
    // clear outputs so a broken kernel cannot reuse a previous result
    cudaCheck(cudaMemset(b.out_f, 0, N * sizeof(float)));
    cudaCheck(cudaMemset(b.out_h, 0, N * sizeof(half)));
    residual_forward(kernel_num, b, N, 256);
    cudaCheck(cudaDeviceSynchronize());
    if (is_fp16(kernel_num)) {
        report_error(b.out_h, ref, N, name);
    } else {
        report_error(b.out_f, ref, N, name);
    }

    // napkin math: estimate the memory bandwidth achieved
    // for each (B,T,C) output element, we do 2 read and 1 write
    size_t elem_bytes = is_fp16(kernel_num) ? sizeof(half) : sizeof(float);
    long memory_ops = (long)N * 3 * elem_bytes;

    // time the kernel at different block sizes
    int block_sizes[] = {32, 64, 128, 256, 512, 1024};
    int num_block_sizes = 6;
    float best_time = 1e9f;
    int best_block = 0;
    for (int j = 0; j < num_block_sizes; j++) {
        int block_size = block_sizes[j];
        int repeat_times = 1000;
        float elapsed_time = benchmark_kernel(repeat_times, residual_forward,
                                              kernel_num, b, N, block_size);
        float memory_bandwidth = memory_ops / elapsed_time / 1e6;
        printf("%-10s | block %4d         | time %.4f ms | bandwidth %6.2f GB/s\n",
               name, block_size, elapsed_time, memory_bandwidth);
        if (elapsed_time < best_time) {
            best_time = elapsed_time;
            best_block = block_size;
        }
    }
    printf("%-10s | BEST block %4d    | time %.4f ms | bandwidth %6.2f GB/s\n\n",
           name, best_block, best_time, memory_ops / best_time / 1e6);
}

int main(int argc, char **argv) {
    setup_main();

    int B = 8;
    int T = 1024;
    int C = 768;
    int N = B * T * C;

    // create host memory of random numbers
    float* out = (float*)malloc(N * sizeof(float));
    float* inp1 = make_random_float(N);
    float* inp2 = make_random_float(N);

    // CPU reference output
    residual_forward_cpu(out, inp1, inp2, N);

    // move to GPU, as both float and half
    Buffers b;
    cudaCheck(cudaMalloc(&b.inp1_f, N * sizeof(float)));
    cudaCheck(cudaMalloc(&b.inp2_f, N * sizeof(float)));
    cudaCheck(cudaMalloc(&b.out_f,  N * sizeof(float)));
    cudaCheck(cudaMalloc(&b.inp1_h, N * sizeof(half)));
    cudaCheck(cudaMalloc(&b.inp2_h, N * sizeof(half)));
    cudaCheck(cudaMalloc(&b.out_h,  N * sizeof(half)));
    cudaCheck(cudaMemcpy(b.inp1_f, inp1, N * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(b.inp2_f, inp2, N * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(memcpy_convert(b.inp1_h, inp1, N));
    cudaCheck(memcpy_convert(b.inp2_h, inp2, N));

    printf("residual forward | N = %d (B=%d, T=%d, C=%d)\n\n", N, B, T, C);

    // read kernel_num from command line; no argument runs all kernels
    if (argc > 1) {
        int kernel_num = atoi(argv[1]);
        if (kernel_num < 1 || kernel_num > NUM_KERNELS) {
            printf("Invalid kernel number\n");
            exit(1);
        }
        run_kernel(kernel_num, b, out, N);
    } else {
        for (int k = 1; k <= NUM_KERNELS; k++) {
            run_kernel(k, b, out, N);
        }
    }

    // free memory
    free(out);
    free(inp1);
    free(inp2);
    cudaCheck(cudaFree(b.inp1_f));
    cudaCheck(cudaFree(b.inp2_f));
    cudaCheck(cudaFree(b.out_f));
    cudaCheck(cudaFree(b.inp1_h));
    cudaCheck(cudaFree(b.inp2_h));
    cudaCheck(cudaFree(b.out_h));

    return 0;
}