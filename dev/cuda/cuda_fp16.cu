// Standalone GPT-2 cast validation and CUDA-event benchmark.
// nvcc -O3 -std=c++17 -arch=sm_75 cuda_fp16.cu -o cast_fp16
// ./cast_fp16 --all -b 4 -t 256 --csv cast_b4_t256.csv
#include "cast_fp16.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace gpt2_cast;

static void check(cudaError_t status, int line) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error at line %d: %s\n", line, cudaGetErrorString(status));
        std::exit(1);
    }
}
#define CHECK(call) check((call), __LINE__)

static void require(bool condition, const char* reason) {
    if (!condition) {
        fprintf(stderr, "FAIL: %s\n", reason);
        std::exit(1);
    }
}

template<class T> struct DeviceBuffer {
    T* data = nullptr;
    explicit DeviceBuffer(size_t n) { CHECK(cudaMalloc(&data, n * sizeof(T))); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { CHECK(cudaFree(data)); }
};

static constexpr Mode modes[] = {Mode::Scalar, Mode::Vectorized};
static constexpr int blocks[] = {32, 64, 128, 256, 512, 1024};
static const char* label(Mode mode) { return mode == Mode::Scalar ? "scalar" : "half2"; }

struct Shape {
    const char* name;
    size_t m, n, k;
    size_t x_count() const { return m * k; }
    size_t w_count() const { return n * k; }
    size_t total() const { return x_count() + w_count(); }
};

struct Plan {
    std::vector<Shape> layers;
    size_t x_max = 0, w_max = 0, elements = 0;
    explicit Plan(size_t m) {
        for (int l = 0; l < 12; ++l) {
            layers.push_back({"qkv", m, 2304, 768});
            layers.push_back({"att_proj", m, 768, 768});
            layers.push_back({"mlp_fc", m, 3072, 768});
            layers.push_back({"mlp_proj", m, 768, 3072});
        }
        layers.push_back({"lm_head", m, 50304, 768});
        for (const auto& s : layers) {
            x_max = std::max(x_max, s.x_count());
            w_max = std::max(w_max, s.w_count());
            elements += s.total();
        }
    }
};

// Both normal and special-value tests check the binary16 encoding. NaN
// payloads may be canonicalized differently on host and device.
static unsigned bits(half h) {
    uint16_t v;
    static_assert(sizeof(v) == sizeof(h), "binary16 expected");
    std::memcpy(&v, &h, sizeof(v));
    return v;
}

static void verify(const half* got, const half* ref, size_t count, const char* name) {
    if (!std::memcmp(got, ref, count * sizeof(half))) return;
    for (size_t i = 0; i < count; ++i) {
        const unsigned a = bits(got[i]), b = bits(ref[i]);
        if (a == b || ((a & 0x7fff) > 0x7c00 && (b & 0x7fff) > 0x7c00)) continue;
        fprintf(stderr, "FAIL %s[%zu]: got %04x, expected %04x\n", name, i, a, b);
        std::exit(1);
    }
}

static void quantization(const std::vector<float>& src, const half* dst, const char* name) {
    double max_abs = 0, max_rel = 0, sq = 0, energy = 0;
    size_t nan_count = 0, inf_count = 0;
    for (size_t i = 0; i < src.size(); ++i) {
        const double y = __half2float(dst[i]), x = src[i];
        if (std::isnan(y)) { ++nan_count; continue; }
        if (std::isinf(y)) { ++inf_count; continue; }
        const double err = std::abs(y - x);
        max_abs = std::max(max_abs, err);
        max_rel = std::max(max_rel, err / (std::abs(x) + 1e-6));
        sq += err * err;
        energy += x * x;
    }
    printf("%s random | max_abs %.6g max_rel %.6g rms %.6g relative_rms %.6g "
           "mismatch_count 0 nan_count %zu inf_count %zu\n", name, max_abs, max_rel,
           std::sqrt(sq / src.size()), std::sqrt(sq / energy), nan_count, inf_count);
    require(!nan_count && !inf_count, "non-finite result for random [-1,1] input");
}

static void test_array(const std::vector<float>& src, int threads, int xoff, int yoff,
                       bool report = false) {
    const size_t n = src.size(), guard = 16, start = guard + yoff, len = start + n + guard;
    DeviceBuffer<float> x(n + xoff);
    DeviceBuffer<half> y(len);
    std::vector<half> result(len), ref(n);
    std::vector<float> unchanged(n);
    for (size_t i = 0; i < n; ++i) ref[i] = __float2half_rn(src[i]);
    CHECK(cudaMemcpy(x.data + xoff, src.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    for (Mode mode : modes) {
        CHECK(cudaMemset(y.data, 0xa5, len * sizeof(half)));
        CHECK(cast_fp16(y.data + start, x.data + xoff, n, mode, threads));
        CHECK(cudaMemcpy(result.data(), y.data, len * sizeof(half), cudaMemcpyDeviceToHost));
        verify(result.data() + start, ref.data(), n, label(mode));
        for (size_t i = 0; i < start; ++i) require(bits(result[i]) == 0xa5a5, "prefix guard");
        for (size_t i = start+n; i < len; ++i) require(bits(result[i]) == 0xa5a5, "suffix guard");
        CHECK(cudaMemcpy(unchanged.data(), x.data + xoff, n * sizeof(float), cudaMemcpyDeviceToHost));
        require(!std::memcmp(src.data(), unchanged.data(), n * sizeof(float)), "FP32 source changed");
        if (report) quantization(src, result.data() + start, label(mode));
    }
}

static void test_correctness() {
    for (Mode mode : modes) CHECK(cast_fp16(nullptr, nullptr, 0, mode));
    require(cast_fp16(nullptr, nullptr, 1) == cudaErrorInvalidValue, "null input accepted");
    require(cast_fp16(nullptr, nullptr, 0, Mode::Scalar, 0) == cudaErrorInvalidValue, "block zero");
    test_array({0.f, -0.f, 1.f, -1.f, 0.5f, 0.1f, 3.1415926f, 1.234567f}, 256, 0, 0);
    const float inf = std::numeric_limits<float>::infinity();
    test_array({65504.f,-65504.f,65520.f,-70000.f,0x1p-14f,0x1p-24f,-0x1p-24f,
                0x1p-25f,1.f+0x1p-11f,1.f+3.f*0x1p-11f,inf,-inf,
                std::numeric_limits<float>::quiet_NaN()}, 32, 0, 0);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    for (int n : {1,2,3,31,32,33,255,256,257,511,512,513,1001,1048577}) {
        std::vector<float> src(n);
        for (auto& f : src) f = dist(rng);
        for (int block : blocks) test_array(src, block, 0, 0, n == 1048577 && block == 256);
        if (n == 513) {
            test_array(src, 256, 1, 0);
            test_array(src, 256, 0, 1);
        }
    }
    puts("PASS correctness: both kernels, boundaries, alignment, guards, FP32 sources, special values");
}

// A fixed random pool with even offsets gives each layer/step different aligned
// data. CPU references are computed once, independent of the GPU output.
struct Inputs {
    std::vector<float> data;
    std::vector<half> ref;
    Inputs(const Plan& p, bool reference) : data(std::max(p.x_max, p.w_max) + 512) {
        std::mt19937 rng(1234);
        std::uniform_real_distribution<float> dist(-1.f, 1.f);
        for (auto& f : data) f = dist(rng);
        if (reference) {
            ref.resize(data.size());
            for (size_t i = 0; i < data.size(); ++i) ref[i] = __float2half_rn(data[i]);
        }
    }
    void upload(float* dst, size_t n, int offset) const {
        CHECK(cudaMemcpy(dst, data.data()+offset, n*sizeof(float), cudaMemcpyHostToDevice));
    }
};

static void test_layers(const Plan& p, const Inputs& inputs, CastWorkspace& ws) {
    DeviceBuffer<float> x(p.x_max), w(p.w_max);
    std::vector<float> original(std::max(p.x_max, p.w_max));
    std::vector<half> output(original.size());
    require(cast_matmul_inputs(ws, x.data, w.data, p.x_max+1, 1, 1) == cudaErrorInvalidValue,
            "input capacity check");
    require(cast_matmul_inputs(ws, x.data, w.data, 1, p.w_max+1, 1) == cudaErrorInvalidValue,
            "weight capacity check");
    cudaStream_t stream;
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    auto readback = [&](float* src, half* dst, size_t n, int offset, const char* name) {
        CHECK(cudaMemcpy(output.data(), dst, n*sizeof(half), cudaMemcpyDeviceToHost));
        verify(output.data(), inputs.ref.data()+offset, n, name);
        CHECK(cudaMemcpy(original.data(), src, n*sizeof(float), cudaMemcpyDeviceToHost));
        require(!std::memcmp(original.data(), inputs.data.data()+offset, n*sizeof(float)),
                "FP32 layer data modified");
    };
    for (Mode mode : modes) {
        // Same pointers and dimensions, first change X only, then W only.
        const Shape& q = p.layers.front();
        for (int change = 0; change < 3; ++change) {
            const int xo = change ? 4 : 0, wo = change == 2 ? 6 : 2;
            if (change != 2) inputs.upload(x.data, q.x_count(), xo);
            if (change != 1) inputs.upload(w.data, q.w_count(), wo);
            CHECK(cudaStreamSynchronize(nullptr));
            CHECK(cast_matmul_inputs(ws, x.data, w.data, q.m, q.n, q.k, mode, 256, stream));
            CHECK(cudaStreamSynchronize(stream));
            readback(x.data, ws.input, q.x_count(), xo, q.name);
            readback(w.data, ws.weight, q.w_count(), wo, q.name);
        }
        printf("PASS %s independent X/W updates at unchanged addresses\n", label(mode));
        for (int step = 0; step < 2; ++step) {
            for (size_t i = 0; i < p.layers.size(); ++i) {
                const auto& s = p.layers[i];
                const int offset = 4 * (step * 49 + int(i));
                inputs.upload(x.data, s.x_count(), offset);
                inputs.upload(w.data, s.w_count(), offset+2);
                // Pageable host copies can finish staging before the device transfer.
                CHECK(cudaStreamSynchronize(nullptr));
                CHECK(cast_matmul_inputs(ws, x.data, w.data, s.m, s.n, s.k, mode, 256, stream));
                CHECK(cudaStreamSynchronize(stream));
                readback(x.data, ws.input, s.x_count(), offset, s.name);
                readback(w.data, ws.weight, s.w_count(), offset+2, s.name);
            }
            printf("PASS multilayer %s step %d: 49 pairs, 98 casts, mismatch_count 0\n",
                   label(mode), step+1);
        }
    }
    CHECK(cudaStreamDestroy(stream));
}

// Keep every layer's FP32 sources at distinct addresses. The full forward
// measurement enqueues 98 casts, with no synchronization between layers.
// Shape microbenchmarks repeatedly access the same tensors (warm cache).
struct Timer {
    cudaEvent_t start, stop;
    FILE* csv;
    int b, t, repeats;

    Timer(int batch, int seq, int runs, const char* path) : b(batch), t(seq), repeats(runs) {
        CHECK(cudaEventCreate(&start));
        CHECK(cudaEventCreate(&stop));
        csv = std::fopen(path, "w");
        require(csv, "cannot open CSV");
        std::fprintf(csv, "B,T,scope,layer,mode,threads,elements,bytes,repeats,median_ms,mean_ms,"
                          "min_ms,p95_ms,effective_GB_s\n");
    }
    ~Timer() {
        CHECK(cudaEventDestroy(start));
        CHECK(cudaEventDestroy(stop));
        require(std::fclose(csv) == 0, "CSV write failed");
    }
    template<class F>
    void measure(const char* scope, const char* layer, Mode mode, int threads, size_t n, F run) {
        std::vector<float> samples(repeats);
        for (int i = 0; i < 5; ++i) run();
        CHECK(cudaStreamSynchronize(nullptr));
        for (auto& sample : samples) {
            CHECK(cudaEventRecord(start));
            run();
            CHECK(cudaEventRecord(stop));
            CHECK(cudaEventSynchronize(stop));
            CHECK(cudaEventElapsedTime(&sample, start, stop));
        }
        std::sort(samples.begin(), samples.end());
        const double median = 0.5 * (samples[(repeats-1)/2] + samples[repeats/2]);
        const double mean = std::accumulate(samples.begin(), samples.end(), 0.0) / repeats;
        const double p95 = samples[(95*repeats+99)/100-1];
        require(median > 0, "non-positive CUDA event duration");
        const double bw = 6.0*n / (median * 1e6);
        printf("%-9s %-10s %-6s %4d | %9.6f %9.6f %9.6f %9.6f | %8.2f\n",
               scope, layer, label(mode), threads, median, mean, samples.front(), p95, bw);
        std::fprintf(csv, "%d,%d,%s,%s,%s,%d,%zu,%zu,%d,%.9f,%.9f,%.9f,%.9f,%.4f\n",
                     b, t, scope, layer, label(mode), threads, n, 6*n, repeats, median,
                     mean, samples.front(), p95, bw);
    }
};

static void benchmark(const Plan& p, const Inputs& inputs, CastWorkspace& ws, Timer& timer) {
    DeviceBuffer<float> storage(p.elements);
    struct Sources { float* x; float* w; };
    std::vector<Sources> sources;
    float* pos = storage.data;
    for (size_t i = 0; i < p.layers.size(); ++i) {
        const Shape& s = p.layers[i];
        sources.push_back({pos, pos+s.x_count()});
        inputs.upload(pos, s.x_count(), 4*int(i));
        inputs.upload(pos+s.x_count(), s.w_count(), 4*int(i)+2);
        pos += s.total();
    }
    auto pair = [&](size_t i, Mode mode) {
        const auto& s = p.layers[i];
        CHECK(cast_matmul_inputs(ws, sources[i].x, sources[i].w, s.m, s.n, s.k, mode));
    };
    auto forward = [&](Mode mode) {
        for (size_t i = 0; i < p.layers.size(); ++i) pair(i, mode);
    };
    // Ramp clocks before the block sweep. Do not include initialization or transfers.
    for (int i = 0; i < 32; ++i) forward(modes[i % 2]);
    CHECK(cudaStreamSynchronize(nullptr));
    puts("scope     layer      mode   block | median_ms   mean_ms    min_ms    p95_ms | eff_GB/s");
    const size_t count = p.layers[2].w_count();
    for (int block : blocks) {
        for (Mode mode : modes) {
            timer.measure("sweep_w", "mlp_fc", mode, block, count, [&] {
                CHECK(cast_fp16(ws.weight, sources[2].w, count, mode, block));
            });
        }
    }
    for (size_t i : {0, 1, 2, 3, 48}) {
        const auto& s = p.layers[i];
        for (Mode mode : modes) {
            timer.measure("input", s.name, mode, 256, s.x_count(), [&] {
                CHECK(cast_fp16(ws.input, sources[i].x, s.x_count(), mode));
            });
            timer.measure("weight", s.name, mode, 256, s.w_count(), [&] {
                CHECK(cast_fp16(ws.weight, sources[i].w, s.w_count(), mode));
            });
            timer.measure("pair", s.name, mode, 256, s.total(), [&] { pair(i, mode); });
        }
    }
    for (Mode mode : modes)
        timer.measure("forward", "49_linear", mode, 256, p.elements, [&] { forward(mode); });
}

static int positive(const char* text, int limit) {
    char* end = nullptr;
    const long v = std::strtol(text, &end, 10);
    require(*text && !*end && v > 0 && v <= limit, "invalid numeric argument");
    return int(v);
}

int main(int argc, char** argv) {
    int b = 4, t = 256, repeats = 51;
    bool test = false, multi = false, bench = false;
    std::string path;
    const char* usage = "./cast_fp16 [--all | --test | --multilayer | --bench] "
                        "[-b B] [-t T] [--repeats 51] [--csv output.csv]";
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help") { puts(usage); return 0; }
        else if (arg == "--test") test = true;
        else if (arg == "--multilayer") multi = true;
        else if (arg == "--bench") bench = true;
        else if (arg == "--all") test = multi = bench = true;
        else if (arg == "-b" && i+1 < argc) b = positive(argv[++i], 1024);
        else if (arg == "-t" && i+1 < argc) t = positive(argv[++i], 1024);
        else if (arg == "--repeats" && i+1 < argc) repeats = positive(argv[++i], 100000);
        else if (arg == "--csv" && i+1 < argc) path = argv[++i];
        else { fprintf(stderr, "%s\n", usage); return 2; }
    }
    if (!test && !multi && !bench) test = multi = bench = true;
    if (path.empty()) path = "cast_b" + std::to_string(b) + "_t" + std::to_string(t) + ".csv";

    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("Device: %s sm_%d%d | B=%d T=%d\n", prop.name, prop.major, prop.minor, b, t);
    if (test) test_correctness();
    if (multi || bench) {
        const Plan p(size_t(b)*t);
        size_t available, total;
        CHECK(cudaMemGetInfo(&available, &total));
        const size_t capacity = p.x_max + p.w_max;
        const size_t bytes = sizeof(half)*capacity + sizeof(float)*(bench ? p.elements : capacity);
        require(bytes <= available, "insufficient device memory for selected shape");
        printf("Scratch %.4f MiB | 49 pairs, 98 casts, %zu logical bytes/forward (no GEMM)\n",
               sizeof(half)*capacity/1048576.0, 6*p.elements);
        CastWorkspace ws;
        CHECK(cast_workspace_init(ws, p.x_max, p.w_max));
        const Inputs inputs(p, multi);
        if (multi) test_layers(p, inputs, ws);
        if (bench) {
            Timer timer(b, t, repeats, path.c_str());
            benchmark(p, inputs, ws, timer);
        }
        CHECK(cast_workspace_free(ws));
        if (bench) printf("CSV: %s\n", path.c_str());
    }
    puts("PASS all requested checks");
    return 0;
}
