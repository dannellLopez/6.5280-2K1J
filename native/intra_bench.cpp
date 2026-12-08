// Optimized intra1 encoder/decoder for benchmarking against cloudpac/codec.py.
// Same pipeline: RGB to YCbCr, 4:2:0, 8x8 DCT, JPEG quant, zigzag RLE.
// The f32 path picks an ISA at runtime: AVX2 (8 blocks) on x86 that has it,
// NEON (4 blocks) on Apple Silicon / AArch64, otherwise one block at a time.
// The f64 path stays in double so its bytes can be checked against Python.

#if defined(__x86_64__) || defined(_M_X64)
#define INTRA_X86 1
#include <cpuid.h>
#include <immintrin.h>
#else
#define INTRA_X86 0
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
#define INTRA_NEON 1
#include <arm_neon.h>
#else
#define INTRA_NEON 0
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int kBlock = 8;
constexpr int kPad = 16;
constexpr int kZigzag[64] = {
    0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18, 11, 4,  5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6,  7,  14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
};

constexpr int kLumaQ[64] = {
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
};
constexpr int kChromaQ[64] = {
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99, 47, 66, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
};

// numpy.linalg.inv of the JFIF forward matrix used by codec.py.
constexpr double kFromYcbcr[9] = {
    1.0, -1.2188941886925875e-06, 1.4019995886573404,
    1.0, -0.34413567816533663, -0.71413615558181243,
    1.0, 1.7720000660738162, 4.0629806304661396e-07,
};

enum class Isa { Scalar, Neon, Avx2 };
Isa g_isa = Isa::Scalar;

const char* isa_name() {
    if (g_isa == Isa::Avx2) return "avx2";
    if (g_isa == Isa::Neon) return "neon";
    return "scalar";
}

inline void cpu_pause() {
#if INTRA_X86
    _mm_pause();
#elif INTRA_NEON
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

inline int round_even(float value) { return static_cast<int>(std::nearbyint(value)); }

#if INTRA_X86
bool cpu_has_avx2() {
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(0, &eax, &ebx, &ecx, &edx) || eax < 7) return false;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return false;
    bool osxsave = (ecx & (1u << 27)) != 0;
    bool avx = (ecx & (1u << 28)) != 0;
    if (!osxsave || !avx) return false;
    unsigned int xcr_lo = 0, xcr_hi = 0;
    __asm__ volatile("xgetbv" : "=a"(xcr_lo), "=d"(xcr_hi) : "c"(0));
    if ((xcr_lo & 6u) != 6u) return false;
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    return (ebx & (1u << 5)) != 0;
}
#endif

void select_isa() {
    const char* forced = std::getenv("INTRA_ISA");
    if (forced && std::strcmp(forced, "scalar") == 0) {
        g_isa = Isa::Scalar;
        return;
    }
#if INTRA_NEON
    if (!forced || std::strcmp(forced, "neon") == 0) {
        g_isa = Isa::Neon;
        return;
    }
#endif
#if INTRA_X86
    if (cpu_has_avx2() && (!forced || std::strcmp(forced, "avx2") == 0)) {
        g_isa = Isa::Avx2;
        return;
    }
#endif
    g_isa = Isa::Scalar;
}

int clamp_quality(int quality) {
    if (quality < 1) return 1;
    if (quality > 95) return 95;
    return quality;
}

int scale_q(int base, int quality) {
    int scale = quality < 50 ? 5000 / quality : 200 - quality * 2;
    int value = (base * scale + 50) / 100;
    if (value < 1) return 1;
    if (value > 255) return 255;
    return value;
}

void build_dct(double T[8][8], float Tf[8][8]) {
    for (int u = 0; u < 8; ++u) {
        double alpha = u == 0 ? 1.0 / std::sqrt(2.0) : 1.0;
        for (int x = 0; x < 8; ++x) {
            double v = 0.5 * alpha * std::cos((2 * x + 1) * u * 3.14159265358979323846 / 16.0);
            T[u][x] = v;
            Tf[u][x] = static_cast<float>(v);
        }
    }
}

void put_i16(std::vector<uint8_t>& out, int value) {
    uint16_t bits = static_cast<uint16_t>(static_cast<int16_t>(value));
    out.push_back(static_cast<uint8_t>(bits >> 8));
    out.push_back(static_cast<uint8_t>(bits & 0xff));
}

void rle_plane(const int16_t* zz, int nblocks, std::vector<uint8_t>& out) {
    int prev = 0;
    for (int b = 0; b < nblocks; ++b) {
        const int16_t* row = zz + b * 64;
        int dc = row[0];
        put_i16(out, dc - prev);
        prev = dc;
        int i = 1;
        while (i < 64) {
            int run = 0;
            while (i < 64 && row[i] == 0) {
                ++run;
                ++i;
            }
            if (i == 64) {
                out.push_back(0);
                out.push_back(0);
                out.push_back(0);
                break;
            }
            out.push_back(static_cast<uint8_t>(run));
            put_i16(out, row[i]);
            ++i;
        }
    }
}

int read_i16(const uint8_t* buf, int len, int& offset) {
    if (offset + 2 > len) {
        std::fprintf(stderr, "truncated intra frame\n");
        std::exit(1);
    }
    int value = (buf[offset] << 8) | buf[offset + 1];
    offset += 2;
    if (value >= 0x8000) value -= 0x10000;
    return value;
}

int rle_decode(const uint8_t* buf, int len, int offset, int nblocks, int16_t* coeffs) {
    std::memset(coeffs, 0, sizeof(int16_t) * nblocks * 64);
    int prev = 0;
    for (int b = 0; b < nblocks; ++b) {
        int delta = read_i16(buf, len, offset);
        prev += delta;
        coeffs[b * 64] = static_cast<int16_t>(prev);
        int i = 1;
        while (i < 64) {
            if (offset + 3 > len) {
                std::fprintf(stderr, "truncated intra frame\n");
                std::exit(1);
            }
            int run = buf[offset];
            int amplitude = (buf[offset + 1] << 8) | buf[offset + 2];
            if (amplitude >= 0x8000) amplitude -= 0x10000;
            offset += 3;
            if (run == 0 && amplitude == 0) break;
            i += run;
            if (i >= 64) {
                std::fprintf(stderr, "bad RLE run\n");
                std::exit(1);
            }
            coeffs[b * 64 + i] = static_cast<int16_t>(amplitude);
            ++i;
        }
    }
    return offset;
}

// Spinning pool: the frame is a fraction of a millisecond, so a mutex wake
// costs more than the work. The calling thread is worker 0.
struct Pool {
    explicit Pool(int threads) : nth(std::max(1, threads)) {
        if (nth == 1) return;
        workers.reserve(nth - 1);
        for (int i = 1; i < nth; ++i) workers.emplace_back([this, i] { loop(i); });
    }
    ~Pool() {
        if (nth == 1) return;
        stop.store(true, std::memory_order_release);
        for (auto& worker : workers) worker.join();
    }
    void parallel(void (*work)(int, int, void*), void* context) {
        if (nth == 1) {
            work(0, 1, context);
            return;
        }
        finished.store(0, std::memory_order_relaxed);
        fn = work;
        ctx = context;
        ticket.fetch_add(1, std::memory_order_release);
        work(0, nth, context);
        while (finished.load(std::memory_order_acquire) < nth - 1) cpu_pause();
    }
    int nth;

private:
    void loop(int tid) {
        int seen = 0;
        while (!stop.load(std::memory_order_acquire)) {
            int current = ticket.load(std::memory_order_acquire);
            if (current == seen) {
                cpu_pause();
                continue;
            }
            seen = current;
            fn(tid, nth, ctx);
            finished.fetch_add(1, std::memory_order_release);
        }
    }
    std::atomic<int> ticket{0};
    std::atomic<int> finished{0};
    std::atomic<bool> stop{false};
    void (*fn)(int, int, void*) = nullptr;
    void* ctx = nullptr;
    std::vector<std::thread> workers;
};

Pool* g_pool = nullptr;

struct QuantJob {
    const float* plane;
    int stride;
    int bw;
    int nblocks;
    const float* T;
    const float* inv_q;
    int16_t* zz;
};

void quant_one_f32(const float* src, int stride, const float* T, const float* inv_q, int16_t* zz) {
    float shifted[8][8];
    for (int row = 0; row < 8; ++row)
        for (int col = 0; col < 8; ++col) shifted[row][col] = src[row * stride + col] - 128.f;
    float tmp[8][8];
    for (int row = 0; row < 8; ++row) {
        for (int v = 0; v < 8; ++v) {
            float acc = 0.f;
            for (int col = 0; col < 8; ++col) acc += shifted[row][col] * T[v * 8 + col];
            tmp[row][v] = acc;
        }
    }
    int16_t natural[64];
    for (int u = 0; u < 8; ++u) {
        for (int v = 0; v < 8; ++v) {
            float acc = 0.f;
            for (int row = 0; row < 8; ++row) acc += T[u * 8 + row] * tmp[row][v];
            natural[u * 8 + v] = static_cast<int16_t>(round_even(acc * inv_q[u * 8 + v]));
        }
    }
    for (int k = 0; k < 64; ++k) zz[k] = natural[kZigzag[k]];
}

#if INTRA_X86
__attribute__((target("avx2,fma")))
void quant8_f32(const float* plane, int stride, int bw, int block0, const float* T, const float* inv_q, int16_t* zz) {
    alignas(32) float packed[8][8][8];
    for (int lane = 0; lane < 8; ++lane) {
        int b = block0 + lane;
        int by = b / bw;
        int bx = b - by * bw;
        const float* src = plane + (by * 8) * stride + bx * 8;
        for (int row = 0; row < 8; ++row)
            for (int col = 0; col < 8; ++col)
                packed[row][col][lane] = src[row * stride + col] - 128.f;
    }
    __m256 in[8][8];
    for (int row = 0; row < 8; ++row)
        for (int col = 0; col < 8; ++col) in[row][col] = _mm256_load_ps(packed[row][col]);
    __m256 tmp[8][8];
    for (int row = 0; row < 8; ++row) {
        for (int v = 0; v < 8; ++v) {
            __m256 acc = _mm256_setzero_ps();
            for (int col = 0; col < 8; ++col)
                acc = _mm256_fmadd_ps(in[row][col], _mm256_set1_ps(T[v * 8 + col]), acc);
            tmp[row][v] = acc;
        }
    }
    alignas(32) int16_t natural[8][64];
    for (int u = 0; u < 8; ++u) {
        for (int v = 0; v < 8; ++v) {
            __m256 acc = _mm256_setzero_ps();
            for (int row = 0; row < 8; ++row)
                acc = _mm256_fmadd_ps(_mm256_set1_ps(T[u * 8 + row]), tmp[row][v], acc);
            acc = _mm256_mul_ps(acc, _mm256_set1_ps(inv_q[u * 8 + v]));
            __m256i as_int = _mm256_cvtps_epi32(acc);
            alignas(32) int32_t lanes[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), as_int);
            for (int lane = 0; lane < 8; ++lane) natural[lane][u * 8 + v] = static_cast<int16_t>(lanes[lane]);
        }
    }
    for (int lane = 0; lane < 8; ++lane) {
        int16_t* dst = zz + lane * 64;
        for (int k = 0; k < 64; ++k) dst[k] = natural[lane][kZigzag[k]];
    }
}
#endif

#if INTRA_NEON
void quant4_neon(const float* plane, int stride, int bw, int block0, const float* T, const float* inv_q, int16_t* zz) {
    alignas(16) float packed[8][8][4];
    for (int lane = 0; lane < 4; ++lane) {
        int b = block0 + lane;
        int by = b / bw;
        int bx = b - by * bw;
        const float* src = plane + (by * 8) * stride + bx * 8;
        for (int row = 0; row < 8; ++row)
            for (int col = 0; col < 8; ++col) packed[row][col][lane] = src[row * stride + col] - 128.f;
    }
    float32x4_t in[8][8];
    for (int row = 0; row < 8; ++row)
        for (int col = 0; col < 8; ++col) in[row][col] = vld1q_f32(packed[row][col]);
    float32x4_t tmp[8][8];
    for (int row = 0; row < 8; ++row) {
        for (int v = 0; v < 8; ++v) {
            float32x4_t acc = vdupq_n_f32(0.f);
            for (int col = 0; col < 8; ++col) acc = vfmaq_f32(acc, in[row][col], vdupq_n_f32(T[v * 8 + col]));
            tmp[row][v] = acc;
        }
    }
    alignas(16) int16_t natural[4][64];
    for (int u = 0; u < 8; ++u) {
        for (int v = 0; v < 8; ++v) {
            float32x4_t acc = vdupq_n_f32(0.f);
            for (int row = 0; row < 8; ++row) acc = vfmaq_f32(acc, vdupq_n_f32(T[u * 8 + row]), tmp[row][v]);
            int32x4_t as_int = vcvtnq_s32_f32(vmulq_f32(acc, vdupq_n_f32(inv_q[u * 8 + v])));
            alignas(16) int32_t lanes[4];
            vst1q_s32(lanes, as_int);
            for (int lane = 0; lane < 4; ++lane) natural[lane][u * 8 + v] = static_cast<int16_t>(lanes[lane]);
        }
    }
    for (int lane = 0; lane < 4; ++lane) {
        int16_t* dst = zz + lane * 64;
        for (int k = 0; k < 64; ++k) dst[k] = natural[lane][kZigzag[k]];
    }
}
#endif

void quant_range(const QuantJob& job, int begin, int end) {
    int b = begin;
#if INTRA_X86
    if (g_isa == Isa::Avx2) {
        for (; b + 8 <= end; b += 8)
            quant8_f32(job.plane, job.stride, job.bw, b, job.T, job.inv_q, job.zz + b * 64);
    }
#endif
#if INTRA_NEON
    if (g_isa == Isa::Neon) {
        for (; b + 4 <= end; b += 4)
            quant4_neon(job.plane, job.stride, job.bw, b, job.T, job.inv_q, job.zz + b * 64);
    }
#endif
    for (; b < end; ++b) {
        int by = b / job.bw;
        int bx = b - by * job.bw;
        quant_one_f32(job.plane + (by * 8) * job.stride + bx * 8, job.stride, job.T, job.inv_q, job.zz + b * 64);
    }
}

void quant_job(int tid, int nth, void* ctx) {
    auto* job = static_cast<QuantJob*>(ctx);
    int begin = static_cast<int>((static_cast<long long>(job->nblocks) * tid) / nth);
    int end = static_cast<int>((static_cast<long long>(job->nblocks) * (tid + 1)) / nth);
    quant_range(*job, begin, end);
}

void quant_one_f64(const double* src, int stride, const double T[8][8], const double* q, int16_t* zz) {
    double shifted[8][8];
    for (int row = 0; row < 8; ++row)
        for (int col = 0; col < 8; ++col) shifted[row][col] = src[row * stride + col] - 128.0;
    double tmp[8][8];
    for (int row = 0; row < 8; ++row) {
        for (int v = 0; v < 8; ++v) {
            double acc = 0.0;
            for (int col = 0; col < 8; ++col) acc += shifted[row][col] * T[v][col];
            tmp[row][v] = acc;
        }
    }
    int16_t natural[64];
    for (int u = 0; u < 8; ++u) {
        for (int v = 0; v < 8; ++v) {
            double acc = 0.0;
            for (int row = 0; row < 8; ++row) acc += T[u][row] * tmp[row][v];
            natural[u * 8 + v] = static_cast<int16_t>(std::nearbyint(acc / q[u * 8 + v]));
        }
    }
    for (int k = 0; k < 64; ++k) zz[k] = natural[kZigzag[k]];
}

int align_up(int n) { return n + (kPad - n % kPad) % kPad; }

struct Encoder;

struct BandJob {
    Encoder* self;
    const uint8_t* rgb;
    int h;
    int w;
    int ph;
    int pw;
};

void encode_band(int tid, int nth, void* ctx);

struct Encoder {
    int quality = 80;
    double Td[8][8]{};
    float Tf[64]{};
    float inv_luma[64]{};
    float inv_chroma[64]{};
    double q_luma[64]{};
    double q_chroma[64]{};
    std::vector<float> y, cb, cr, cb2, cr2;
    std::vector<double> yd, cbd, crd, cb2d, cr2d;
    std::vector<int16_t> zz;
    Pool* pool = nullptr;

    explicit Encoder(int q) : quality(clamp_quality(q)) {
        build_dct(Td, reinterpret_cast<float(*)[8]>(Tf));
        for (int i = 0; i < 64; ++i) {
            q_luma[i] = scale_q(kLumaQ[i], quality);
            q_chroma[i] = scale_q(kChromaQ[i], quality);
            inv_luma[i] = 1.f / static_cast<float>(q_luma[i]);
            inv_chroma[i] = 1.f / static_cast<float>(q_chroma[i]);
        }
    }

    void color_band(const uint8_t* rgb, int h, int w, int pw, int row0, int row1) {
        for (int row = row0; row < row1; ++row) {
            int sy = std::min(row, h - 1);
            for (int col = 0; col < pw; ++col) {
                int sx = std::min(col, w - 1);
                const uint8_t* p = rgb + (sy * w + sx) * 3;
                float r = p[0], g = p[1], b = p[2];
                int i = row * pw + col;
                y[i] = 0.299f * r + 0.587f * g + 0.114f * b;
                cb[i] = -0.168736f * r - 0.331264f * g + 0.5f * b + 128.f;
                cr[i] = 0.5f * r - 0.418688f * g - 0.081312f * b + 128.f;
            }
        }
        int cw = pw / 2;
        for (int row = row0 / 2; row < row1 / 2; ++row) {
            for (int col = 0; col < cw; ++col) {
                float sb = 0.f, sr = 0.f;
                for (int dy = 0; dy < 2; ++dy)
                    for (int dx = 0; dx < 2; ++dx) {
                        int i = (row * 2 + dy) * pw + (col * 2 + dx);
                        sb += cb[i];
                        sr += cr[i];
                    }
                cb2[row * cw + col] = sb * 0.25f;
                cr2[row * cw + col] = sr * 0.25f;
            }
        }
    }

    void color_f64(const uint8_t* rgb, int h, int w, int ph, int pw) {
        yd.resize(ph * pw);
        cbd.resize(ph * pw);
        crd.resize(ph * pw);
        for (int row = 0; row < ph; ++row) {
            int sy = std::min(row, h - 1);
            for (int col = 0; col < pw; ++col) {
                int sx = std::min(col, w - 1);
                const uint8_t* p = rgb + (sy * w + sx) * 3;
                double r = p[0], g = p[1], b = p[2];
                int i = row * pw + col;
                yd[i] = 0.299 * r + 0.587 * g + 0.114 * b;
                cbd[i] = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0;
                crd[i] = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0;
            }
        }
        int ch = ph / 2, cw = pw / 2;
        cb2d.resize(ch * cw);
        cr2d.resize(ch * cw);
        for (int row = 0; row < ch; ++row) {
            for (int col = 0; col < cw; ++col) {
                double sb = 0.0, sr = 0.0;
                for (int dy = 0; dy < 2; ++dy)
                    for (int dx = 0; dx < 2; ++dx) {
                        int i = (row * 2 + dy) * pw + (col * 2 + dx);
                        sb += cbd[i];
                        sr += crd[i];
                    }
                cb2d[row * cw + col] = sb * 0.25;
                cr2d[row * cw + col] = sr * 0.25;
            }
        }
    }

    void quant_f32(const float* plane, int stride, int bw, int nblocks, const float* inv_q, int16_t* dest) {
        QuantJob job{plane, stride, bw, nblocks, Tf, inv_q, dest};
        if (pool) pool->parallel(quant_job, &job);
        else quant_range(job, 0, nblocks);
    }

    void quant_f64_plane(const double* plane, int stride, int bw, int bh, const double* q, int16_t* dest) {
        int n = bw * bh;
        for (int b = 0; b < n; ++b) {
            int by = b / bw;
            int bx = b - by * bw;
            quant_one_f64(plane + (by * 8) * stride + bx * 8, stride, Td, q, dest + b * 64);
        }
    }

    void encode(const uint8_t* rgb, int h, int w, bool f32, std::vector<uint8_t>& out) {
        int ph = align_up(h), pw = align_up(w);
        out.clear();
        out.reserve(256 * 1024);
        out.insert(out.end(), {'C', 'P', 'A', 'C', 1, 1, static_cast<uint8_t>(quality)});
        out.push_back(static_cast<uint8_t>(w >> 8));
        out.push_back(static_cast<uint8_t>(w & 255));
        out.push_back(static_cast<uint8_t>(h >> 8));
        out.push_back(static_cast<uint8_t>(h & 255));
        int luma_blocks = (ph / 8) * (pw / 8);
        int chroma_blocks = (ph / 16) * (pw / 16);
        zz.resize((luma_blocks + 2 * chroma_blocks) * 64);
        if (f32) {
            y.resize(ph * pw);
            cb.resize(ph * pw);
            cr.resize(ph * pw);
            cb2.resize((ph / 2) * (pw / 2));
            cr2.resize(cb2.size());
            BandJob job{this, rgb, h, w, ph, pw};
            if (pool) pool->parallel(encode_band, &job);
            else encode_band(0, 1, &job);
            rle_plane(zz.data(), luma_blocks, out);
            rle_plane(zz.data() + luma_blocks * 64, chroma_blocks, out);
            rle_plane(zz.data() + (luma_blocks + chroma_blocks) * 64, chroma_blocks, out);
        } else {
            color_f64(rgb, h, w, ph, pw);
            quant_f64_plane(yd.data(), pw, pw / 8, ph / 8, q_luma, zz.data());
            rle_plane(zz.data(), luma_blocks, out);
            quant_f64_plane(cb2d.data(), pw / 2, pw / 16, ph / 16, q_chroma, zz.data());
            rle_plane(zz.data(), chroma_blocks, out);
            quant_f64_plane(cr2d.data(), pw / 2, pw / 16, ph / 16, q_chroma, zz.data());
            rle_plane(zz.data(), chroma_blocks, out);
        }
    }
};

void encode_band(int tid, int nth, void* ctx) {
    auto* job = static_cast<BandJob*>(ctx);
    Encoder* enc = job->self;
    int bands = job->ph / 16;
    int b0 = bands * tid / nth;
    int b1 = bands * (tid + 1) / nth;
    if (b0 == b1) return;
    enc->color_band(job->rgb, job->h, job->w, job->pw, b0 * 16, b1 * 16);
    int luma_bw = job->pw / 8;
    int luma_blocks = (job->ph / 8) * luma_bw;
    int chroma_bw = job->pw / 16;
    int chroma_blocks = (job->ph / 16) * chroma_bw;
    QuantJob luma{enc->y.data(), job->pw, luma_bw, luma_blocks, enc->Tf, enc->inv_luma, enc->zz.data()};
    quant_range(luma, b0 * 2 * luma_bw, b1 * 2 * luma_bw);
    int16_t* cbz = enc->zz.data() + luma_blocks * 64;
    int16_t* crz = cbz + chroma_blocks * 64;
    QuantJob cb{enc->cb2.data(), job->pw / 2, chroma_bw, chroma_blocks, enc->Tf, enc->inv_chroma, cbz};
    QuantJob cr{enc->cr2.data(), job->pw / 2, chroma_bw, chroma_blocks, enc->Tf, enc->inv_chroma, crz};
    quant_range(cb, b0 * chroma_bw, b1 * chroma_bw);
    quant_range(cr, b0 * chroma_bw, b1 * chroma_bw);
}

void idct_f64(const int16_t* zz, int bw, int bh, const double* q, const double T[8][8], double* plane, int stride) {
    int n = bw * bh;
    for (int b = 0; b < n; ++b) {
        double freq[8][8] = {};
        const int16_t* row = zz + b * 64;
        for (int k = 0; k < 64; ++k) {
            int nat = kZigzag[k];
            freq[nat / 8][nat % 8] = row[k] * q[nat];
        }
        double tmp[8][8];
        for (int row_i = 0; row_i < 8; ++row_i)
            for (int v = 0; v < 8; ++v) {
                double acc = 0.0;
                for (int u = 0; u < 8; ++u) acc += T[u][row_i] * freq[u][v];
                tmp[row_i][v] = acc;
            }
        int by = b / bw, bx = b - by * bw;
        double* dst = plane + (by * 8) * stride + bx * 8;
        for (int row_i = 0; row_i < 8; ++row_i)
            for (int col = 0; col < 8; ++col) {
                double acc = 0.0;
                for (int v = 0; v < 8; ++v) acc += tmp[row_i][v] * T[v][col];
                dst[row_i * stride + col] = acc + 128.0;
            }
    }
}

#if INTRA_X86
__attribute__((target("avx2,fma")))
void idct8_f32(const int16_t* zz, int bw, int block0, const float* inv_was_q, const float* T, float* plane, int stride) {
    __m256 freq[8][8];
    for (int u = 0; u < 8; ++u)
        for (int v = 0; v < 8; ++v) freq[u][v] = _mm256_setzero_ps();
    for (int k = 0; k < 64; ++k) {
        int nat = kZigzag[k];
        alignas(32) float lanes[8];
        for (int lane = 0; lane < 8; ++lane) lanes[lane] = zz[(block0 + lane) * 64 + k] * inv_was_q[nat];
        freq[nat / 8][nat % 8] = _mm256_load_ps(lanes);
    }
    __m256 tmp[8][8];
    for (int row = 0; row < 8; ++row)
        for (int v = 0; v < 8; ++v) {
            __m256 acc = _mm256_setzero_ps();
            for (int u = 0; u < 8; ++u) acc = _mm256_fmadd_ps(_mm256_set1_ps(T[u * 8 + row]), freq[u][v], acc);
            tmp[row][v] = acc;
        }
    int origin[8];
    for (int lane = 0; lane < 8; ++lane) {
        int b = block0 + lane;
        int by = b / bw;
        int bx = b - by * bw;
        origin[lane] = (by * 8) * stride + bx * 8;
    }
    for (int row = 0; row < 8; ++row)
        for (int col = 0; col < 8; ++col) {
            __m256 acc = _mm256_setzero_ps();
            for (int v = 0; v < 8; ++v) acc = _mm256_fmadd_ps(tmp[row][v], _mm256_set1_ps(T[v * 8 + col]), acc);
            acc = _mm256_add_ps(acc, _mm256_set1_ps(128.f));
            alignas(32) float lanes[8];
            _mm256_store_ps(lanes, acc);
            for (int lane = 0; lane < 8; ++lane) plane[origin[lane] + row * stride + col] = lanes[lane];
        }
}
#endif

void idct_one_f32(const int16_t* src, int bw, int b, const float* q, const float* T, float* plane, int stride) {
    float freq[8][8] = {};
    const int16_t* row = src + b * 64;
    for (int k = 0; k < 64; ++k) {
        int nat = kZigzag[k];
        freq[nat / 8][nat % 8] = row[k] * q[nat];
    }
    float tmp[8][8];
    for (int y = 0; y < 8; ++y)
        for (int v = 0; v < 8; ++v) {
            float acc = 0.f;
            for (int u = 0; u < 8; ++u) acc += T[u * 8 + y] * freq[u][v];
            tmp[y][v] = acc;
        }
    int by = b / bw, bx = b - by * bw;
    float* dst = plane + (by * 8) * stride + bx * 8;
    for (int y = 0; y < 8; ++y)
        for (int x = 0; x < 8; ++x) {
            float acc = 0.f;
            for (int v = 0; v < 8; ++v) acc += tmp[y][v] * T[v * 8 + x];
            dst[y * stride + x] = acc + 128.f;
        }
}

#if INTRA_NEON
void idct4_neon(const int16_t* zz, int bw, int block0, const float* q, const float* T, float* plane, int stride) {
    float32x4_t freq[8][8];
    for (int u = 0; u < 8; ++u)
        for (int v = 0; v < 8; ++v) freq[u][v] = vdupq_n_f32(0.f);
    for (int k = 0; k < 64; ++k) {
        int nat = kZigzag[k];
        alignas(16) float lanes[4];
        for (int lane = 0; lane < 4; ++lane) lanes[lane] = zz[(block0 + lane) * 64 + k] * q[nat];
        freq[nat / 8][nat % 8] = vld1q_f32(lanes);
    }
    float32x4_t tmp[8][8];
    for (int row = 0; row < 8; ++row)
        for (int v = 0; v < 8; ++v) {
            float32x4_t acc = vdupq_n_f32(0.f);
            for (int u = 0; u < 8; ++u) acc = vfmaq_f32(acc, vdupq_n_f32(T[u * 8 + row]), freq[u][v]);
            tmp[row][v] = acc;
        }
    int origin[4];
    for (int lane = 0; lane < 4; ++lane) {
        int block = block0 + lane;
        int by = block / bw;
        int bx = block - by * bw;
        origin[lane] = (by * 8) * stride + bx * 8;
    }
    for (int row = 0; row < 8; ++row)
        for (int col = 0; col < 8; ++col) {
            float32x4_t acc = vdupq_n_f32(0.f);
            for (int v = 0; v < 8; ++v) acc = vfmaq_f32(acc, tmp[row][v], vdupq_n_f32(T[v * 8 + col]));
            acc = vaddq_f32(acc, vdupq_n_f32(128.f));
            alignas(16) float lanes[4];
            vst1q_f32(lanes, acc);
            for (int lane = 0; lane < 4; ++lane) plane[origin[lane] + row * stride + col] = lanes[lane];
        }
}
#endif

void idct_range(const int16_t* src, int bw, int begin, int end, const float* q, const float* T, float* plane, int stride) {
    int b = begin;
#if INTRA_X86
    if (g_isa == Isa::Avx2) {
        for (; b + 8 <= end; b += 8) idct8_f32(src, bw, b, q, T, plane, stride);
    }
#endif
#if INTRA_NEON
    if (g_isa == Isa::Neon) {
        for (; b + 4 <= end; b += 4) idct4_neon(src, bw, b, q, T, plane, stride);
    }
#endif
    for (; b < end; ++b) idct_one_f32(src, bw, b, q, T, plane, stride);
}

struct DecodeJob {
    const float* T;
    const float* qy;
    const float* qc;
    int16_t* zz;
    float* y;
    float* c2;
    float* r2;
    uint8_t* rgb;
    int h;
    int w;
    int ph;
    int pw;
};

void write_rgb(const DecodeJob* job, int row0, int row1);

void decode_band(int tid, int nth, void* ctx) {
    auto* job = static_cast<DecodeJob*>(ctx);
    int bands = job->ph / 16;
    int b0 = bands * tid / nth;
    int b1 = bands * (tid + 1) / nth;
    if (b0 == b1) return;
    int luma_bw = job->pw / 8;
    int luma_blocks = (job->ph / 8) * luma_bw;
    int chroma_bw = job->pw / 16;
    int chroma_blocks = (job->ph / 16) * chroma_bw;
    idct_range(job->zz, luma_bw, b0 * 2 * luma_bw, b1 * 2 * luma_bw, job->qy, job->T, job->y, job->pw);
    idct_range(job->zz + luma_blocks * 64, chroma_bw, b0 * chroma_bw, b1 * chroma_bw, job->qc, job->T, job->c2, job->pw / 2);
    idct_range(job->zz + (luma_blocks + chroma_blocks) * 64, chroma_bw, b0 * chroma_bw, b1 * chroma_bw, job->qc, job->T, job->r2, job->pw / 2);
    write_rgb(job, b0 * 16, std::min(b1 * 16, job->h));
}

inline int clip_u8(float value) {
    int rounded = round_even(value);
    if (rounded < 0) return 0;
    if (rounded > 255) return 255;
    return rounded;
}

void write_rgb_scalar(const DecodeJob* job, int row0, int row1) {
    const int cw = job->pw / 2;
    for (int row = row0; row < row1; ++row) {
        const float* yrow = job->y + row * job->pw;
        const float* cbrow = job->c2 + (row / 2) * cw;
        const float* crrow = job->r2 + (row / 2) * cw;
        uint8_t* dst = job->rgb + row * job->w * 3;
        for (int col = 0; col < job->w; ++col) {
            float Y = yrow[col];
            float Cb = cbrow[col / 2] - 128.f;
            float Cr = crrow[col / 2] - 128.f;
            dst[col * 3] = static_cast<uint8_t>(clip_u8(static_cast<float>(kFromYcbcr[0]) * Y + static_cast<float>(kFromYcbcr[1]) * Cb + static_cast<float>(kFromYcbcr[2]) * Cr));
            dst[col * 3 + 1] = static_cast<uint8_t>(clip_u8(static_cast<float>(kFromYcbcr[3]) * Y + static_cast<float>(kFromYcbcr[4]) * Cb + static_cast<float>(kFromYcbcr[5]) * Cr));
            dst[col * 3 + 2] = static_cast<uint8_t>(clip_u8(static_cast<float>(kFromYcbcr[6]) * Y + static_cast<float>(kFromYcbcr[7]) * Cb + static_cast<float>(kFromYcbcr[8]) * Cr));
        }
    }
}

#if INTRA_X86
__attribute__((target("avx2,fma")))
void write_rgb_avx(const DecodeJob* job, int row0, int row1) {
    const __m256 m0 = _mm256_set1_ps(static_cast<float>(kFromYcbcr[0]));
    const __m256 m1 = _mm256_set1_ps(static_cast<float>(kFromYcbcr[1]));
    const __m256 m2 = _mm256_set1_ps(static_cast<float>(kFromYcbcr[2]));
    const __m256 m3 = _mm256_set1_ps(static_cast<float>(kFromYcbcr[3]));
    const __m256 m4 = _mm256_set1_ps(static_cast<float>(kFromYcbcr[4]));
    const __m256 m5 = _mm256_set1_ps(static_cast<float>(kFromYcbcr[5]));
    const __m256 m6 = _mm256_set1_ps(static_cast<float>(kFromYcbcr[6]));
    const __m256 m7 = _mm256_set1_ps(static_cast<float>(kFromYcbcr[7]));
    const __m256 m8 = _mm256_set1_ps(static_cast<float>(kFromYcbcr[8]));
    const __m256 bias = _mm256_set1_ps(128.f);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i max255 = _mm256_set1_epi32(255);
    const int cw = job->pw / 2;
    for (int row = row0; row < row1; ++row) {
        const float* yrow = job->y + row * job->pw;
        const float* cbrow = job->c2 + (row / 2) * cw;
        const float* crrow = job->r2 + (row / 2) * cw;
        uint8_t* dst = job->rgb + row * job->w * 3;
        int col = 0;
        for (; col + 8 <= job->w; col += 8) {
            alignas(32) float cb_l[8], cr_l[8];
            for (int i = 0; i < 8; ++i) {
                cb_l[i] = cbrow[(col + i) / 2];
                cr_l[i] = crrow[(col + i) / 2];
            }
            __m256 Y = _mm256_loadu_ps(yrow + col);
            __m256 Cb = _mm256_sub_ps(_mm256_load_ps(cb_l), bias);
            __m256 Cr = _mm256_sub_ps(_mm256_load_ps(cr_l), bias);
            __m256i ir = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(
                _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(m0, Y), _mm256_mul_ps(m1, Cb)), _mm256_mul_ps(m2, Cr))), zero), max255);
            __m256i ig = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(
                _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(m3, Y), _mm256_mul_ps(m4, Cb)), _mm256_mul_ps(m5, Cr))), zero), max255);
            __m256i ib = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(
                _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(m6, Y), _mm256_mul_ps(m7, Cb)), _mm256_mul_ps(m8, Cr))), zero), max255);
            alignas(32) int32_t rr[8], gg[8], bb[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(rr), ir);
            _mm256_store_si256(reinterpret_cast<__m256i*>(gg), ig);
            _mm256_store_si256(reinterpret_cast<__m256i*>(bb), ib);
            for (int i = 0; i < 8; ++i) {
                dst[(col + i) * 3] = static_cast<uint8_t>(rr[i]);
                dst[(col + i) * 3 + 1] = static_cast<uint8_t>(gg[i]);
                dst[(col + i) * 3 + 2] = static_cast<uint8_t>(bb[i]);
            }
        }
        for (; col < job->w; ++col) {
            float Y = yrow[col];
            float Cb = cbrow[col / 2] - 128.f;
            float Cr = crrow[col / 2] - 128.f;
            dst[col * 3] = static_cast<uint8_t>(clip_u8(static_cast<float>(kFromYcbcr[0]) * Y + static_cast<float>(kFromYcbcr[1]) * Cb + static_cast<float>(kFromYcbcr[2]) * Cr));
            dst[col * 3 + 1] = static_cast<uint8_t>(clip_u8(static_cast<float>(kFromYcbcr[3]) * Y + static_cast<float>(kFromYcbcr[4]) * Cb + static_cast<float>(kFromYcbcr[5]) * Cr));
            dst[col * 3 + 2] = static_cast<uint8_t>(clip_u8(static_cast<float>(kFromYcbcr[6]) * Y + static_cast<float>(kFromYcbcr[7]) * Cb + static_cast<float>(kFromYcbcr[8]) * Cr));
        }
    }
}
#endif

#if INTRA_NEON
void write_rgb_neon(const DecodeJob* job, int row0, int row1) {
    const float32x4_t m0 = vdupq_n_f32(static_cast<float>(kFromYcbcr[0]));
    const float32x4_t m1 = vdupq_n_f32(static_cast<float>(kFromYcbcr[1]));
    const float32x4_t m2 = vdupq_n_f32(static_cast<float>(kFromYcbcr[2]));
    const float32x4_t m3 = vdupq_n_f32(static_cast<float>(kFromYcbcr[3]));
    const float32x4_t m4 = vdupq_n_f32(static_cast<float>(kFromYcbcr[4]));
    const float32x4_t m5 = vdupq_n_f32(static_cast<float>(kFromYcbcr[5]));
    const float32x4_t m6 = vdupq_n_f32(static_cast<float>(kFromYcbcr[6]));
    const float32x4_t m7 = vdupq_n_f32(static_cast<float>(kFromYcbcr[7]));
    const float32x4_t m8 = vdupq_n_f32(static_cast<float>(kFromYcbcr[8]));
    const float32x4_t bias = vdupq_n_f32(128.f);
    const int32x4_t zero = vdupq_n_s32(0);
    const int32x4_t max255 = vdupq_n_s32(255);
    const int cw = job->pw / 2;
    for (int row = row0; row < row1; ++row) {
        const float* yrow = job->y + row * job->pw;
        const float* cbrow = job->c2 + (row / 2) * cw;
        const float* crrow = job->r2 + (row / 2) * cw;
        uint8_t* dst = job->rgb + row * job->w * 3;
        int col = 0;
        for (; col + 4 <= job->w; col += 4) {
            alignas(16) float cb_l[4], cr_l[4];
            for (int i = 0; i < 4; ++i) {
                cb_l[i] = cbrow[(col + i) / 2];
                cr_l[i] = crrow[(col + i) / 2];
            }
            float32x4_t Y = vld1q_f32(yrow + col);
            float32x4_t Cb = vsubq_f32(vld1q_f32(cb_l), bias);
            float32x4_t Cr = vsubq_f32(vld1q_f32(cr_l), bias);
            int32x4_t ir = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmlaq_f32(vmlaq_f32(vmulq_f32(m0, Y), m1, Cb), m2, Cr)), zero), max255);
            int32x4_t ig = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmlaq_f32(vmlaq_f32(vmulq_f32(m3, Y), m4, Cb), m5, Cr)), zero), max255);
            int32x4_t ib = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmlaq_f32(vmlaq_f32(vmulq_f32(m6, Y), m7, Cb), m8, Cr)), zero), max255);
            alignas(16) int32_t rr[4], gg[4], bb[4];
            vst1q_s32(rr, ir);
            vst1q_s32(gg, ig);
            vst1q_s32(bb, ib);
            for (int i = 0; i < 4; ++i) {
                dst[(col + i) * 3] = static_cast<uint8_t>(rr[i]);
                dst[(col + i) * 3 + 1] = static_cast<uint8_t>(gg[i]);
                dst[(col + i) * 3 + 2] = static_cast<uint8_t>(bb[i]);
            }
        }
        for (; col < job->w; ++col) {
            float Y = yrow[col];
            float Cb = cbrow[col / 2] - 128.f;
            float Cr = crrow[col / 2] - 128.f;
            dst[col * 3] = static_cast<uint8_t>(clip_u8(static_cast<float>(kFromYcbcr[0]) * Y + static_cast<float>(kFromYcbcr[1]) * Cb + static_cast<float>(kFromYcbcr[2]) * Cr));
            dst[col * 3 + 1] = static_cast<uint8_t>(clip_u8(static_cast<float>(kFromYcbcr[3]) * Y + static_cast<float>(kFromYcbcr[4]) * Cb + static_cast<float>(kFromYcbcr[5]) * Cr));
            dst[col * 3 + 2] = static_cast<uint8_t>(clip_u8(static_cast<float>(kFromYcbcr[6]) * Y + static_cast<float>(kFromYcbcr[7]) * Cb + static_cast<float>(kFromYcbcr[8]) * Cr));
        }
    }
}
#endif

void write_rgb(const DecodeJob* job, int row0, int row1) {
#if INTRA_X86
    if (g_isa == Isa::Avx2) {
        write_rgb_avx(job, row0, row1);
        return;
    }
#endif
#if INTRA_NEON
    if (g_isa == Isa::Neon) {
        write_rgb_neon(job, row0, row1);
        return;
    }
#endif
    write_rgb_scalar(job, row0, row1);
}

void decode_f32(Encoder& enc, const uint8_t* data, int len, std::vector<uint8_t>& rgb) {
    if (len < 11 || std::memcmp(data, "CPAC", 4) != 0) {
        std::fprintf(stderr, "not an intra1 frame\n");
        std::exit(1);
    }
    int w = (data[7] << 8) | data[8];
    int h = (data[9] << 8) | data[10];
    int ph = align_up(h), pw = align_up(w);
    int lb = (ph / 8) * (pw / 8);
    int cb = (ph / 16) * (pw / 16);
    static std::vector<int16_t> zz;
    static std::vector<float> y, c2, r2;
    static float qf_l[64], qf_c[64];
    static int cached_q = -1;
    if (cached_q != enc.quality) {
        for (int i = 0; i < 64; ++i) {
            qf_l[i] = static_cast<float>(enc.q_luma[i]);
            qf_c[i] = static_cast<float>(enc.q_chroma[i]);
        }
        cached_q = enc.quality;
    }
    zz.resize((lb + 2 * cb) * 64);
    y.resize(ph * pw);
    c2.resize((ph / 2) * (pw / 2));
    r2.resize(c2.size());
    int offset = 11;
    offset = rle_decode(data, len, offset, lb, zz.data());
    offset = rle_decode(data, len, offset, cb, zz.data() + lb * 64);
    offset = rle_decode(data, len, offset, cb, zz.data() + (lb + cb) * 64);
    if (offset != len) {
        std::fprintf(stderr, "trailing bytes\n");
        std::exit(1);
    }
    rgb.resize(h * w * 3);
    DecodeJob djob{enc.Tf, qf_l, qf_c, zz.data(), y.data(), c2.data(), r2.data(), rgb.data(), h, w, ph, pw};
    if (g_pool) g_pool->parallel(decode_band, &djob);
    else decode_band(0, 1, &djob);
}

void decode_f64(Encoder& enc, const uint8_t* data, int len, std::vector<uint8_t>& rgb) {
    if (len < 11 || std::memcmp(data, "CPAC", 4) != 0) {
        std::fprintf(stderr, "not an intra1 frame\n");
        std::exit(1);
    }
    int w = (data[7] << 8) | data[8];
    int h = (data[9] << 8) | data[10];
    int ph = align_up(h), pw = align_up(w);
    int lb = (ph / 8) * (pw / 8);
    int cb = (ph / 16) * (pw / 16);
    std::vector<int16_t> zz((lb + 2 * cb) * 64);
    int offset = 11;
    offset = rle_decode(data, len, offset, lb, zz.data());
    offset = rle_decode(data, len, offset, cb, zz.data() + lb * 64);
    offset = rle_decode(data, len, offset, cb, zz.data() + (lb + cb) * 64);
    std::vector<double> y(ph * pw), c2((ph / 2) * (pw / 2)), r2((ph / 2) * (pw / 2));
    idct_f64(zz.data(), pw / 8, ph / 8, enc.q_luma, enc.Td, y.data(), pw);
    idct_f64(zz.data() + lb * 64, pw / 16, ph / 16, enc.q_chroma, enc.Td, c2.data(), pw / 2);
    idct_f64(zz.data() + (lb + cb) * 64, pw / 16, ph / 16, enc.q_chroma, enc.Td, r2.data(), pw / 2);
    rgb.resize(h * w * 3);
    for (int row = 0; row < h; ++row) {
        for (int col = 0; col < w; ++col) {
            double Y = y[row * pw + col];
            double Cb = c2[(row / 2) * (pw / 2) + (col / 2)] - 128.0;
            double Cr = r2[(row / 2) * (pw / 2) + (col / 2)] - 128.0;
            double r = kFromYcbcr[0] * Y + kFromYcbcr[1] * Cb + kFromYcbcr[2] * Cr;
            double g = kFromYcbcr[3] * Y + kFromYcbcr[4] * Cb + kFromYcbcr[5] * Cr;
            double b = kFromYcbcr[6] * Y + kFromYcbcr[7] * Cb + kFromYcbcr[8] * Cr;
            auto clip = [](double v) {
                int i = static_cast<int>(std::nearbyint(v));
                if (i < 0) return 0;
                if (i > 255) return 255;
                return i;
            };
            uint8_t* p = rgb.data() + (row * w + col) * 3;
            p[0] = static_cast<uint8_t>(clip(r));
            p[1] = static_cast<uint8_t>(clip(g));
            p[2] = static_cast<uint8_t>(clip(b));
        }
    }
}

bool read_all(FILE* fp, void* dst, size_t n) {
    return std::fread(dst, 1, n, fp) == n;
}

uint32_t read_u32(FILE* fp) {
    uint32_t v = 0;
    if (!read_all(fp, &v, 4)) {
        std::fprintf(stderr, "short input\n");
        std::exit(1);
    }
    return v;
}

void write_u32(FILE* fp, uint32_t v) { std::fwrite(&v, 4, 1, fp); }

double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: intra_bench <frames.bin> <encode-f32|encode-f64|decode-f32|decode-f64> <out> [reps] [threads]\n");
        return 2;
    }
    std::string mode = argv[2];
    int reps = argc > 4 ? std::atoi(argv[4]) : 50;
    int threads = argc > 5 ? std::atoi(argv[5]) : 8;
    if (threads < 1) threads = 1;
    if (reps < 1) reps = 1;
    select_isa();
    std::fprintf(stderr, "isa %s\n", isa_name());
    Pool pool(threads);
    g_pool = threads > 1 ? &pool : nullptr;

    bool encode = mode.rfind("encode", 0) == 0;
    bool f32 = mode.find("f32") != std::string::npos;
    FILE* in = std::fopen(argv[1], "rb");
    if (!in) {
        std::perror(argv[1]);
        return 1;
    }
    if (!encode) {
        FILE* stream = in;
        uint32_t ns = read_u32(stream);
        std::vector<std::vector<uint8_t>> coded(ns);
        for (uint32_t i = 0; i < ns; ++i) {
            uint32_t len = read_u32(stream);
            coded[i].resize(len);
            if (!read_all(stream, coded[i].data(), len)) return 1;
        }
        std::fclose(stream);
        int q = coded.empty() ? 80 : coded[0][6];
        Encoder enc(q);
        std::vector<std::vector<uint8_t>> decoded(ns);
        auto decode_all = [&] {
            for (uint32_t i = 0; i < ns; ++i) {
                if (f32) decode_f32(enc, coded[i].data(), static_cast<int>(coded[i].size()), decoded[i]);
                else decode_f64(enc, coded[i].data(), static_cast<int>(coded[i].size()), decoded[i]);
            }
        };
        decode_all();
        double t0 = now_ms();
        for (int rep = 0; rep < reps; ++rep) decode_all();
        double ms = (now_ms() - t0) / (reps * static_cast<double>(ns));
        FILE* out = std::fopen(argv[3], "wb");
        uint32_t pix = static_cast<uint32_t>(decoded[0].size());
        write_u32(out, ns);
        write_u32(out, pix);
        for (uint32_t i = 0; i < ns; ++i) std::fwrite(decoded[i].data(), 1, decoded[i].size(), out);
        std::fclose(out);
        std::printf("%.6f\n", ms);
        return 0;
    }

    uint32_t n = read_u32(in), h = read_u32(in), w = read_u32(in), quality = read_u32(in);
    std::vector<uint8_t> frames(static_cast<size_t>(n) * h * w * 3);
    if (!read_all(in, frames.data(), frames.size())) {
        std::fprintf(stderr, "short frame file\n");
        return 1;
    }
    std::fclose(in);
    size_t frame_bytes = static_cast<size_t>(h) * w * 3;

    Encoder enc(static_cast<int>(quality));
    enc.pool = g_pool;
    std::vector<std::vector<uint8_t>> outputs(n);
    auto once = [&] {
        for (uint32_t i = 0; i < n; ++i) enc.encode(frames.data() + i * frame_bytes, h, w, f32, outputs[i]);
    };

    once();
    double t0 = now_ms();
    for (int rep = 0; rep < reps; ++rep) once();
    double ms = (now_ms() - t0) / (reps * static_cast<double>(n));
    FILE* out = std::fopen(argv[3], "wb");
    write_u32(out, n);
    for (uint32_t i = 0; i < n; ++i) {
        write_u32(out, static_cast<uint32_t>(outputs[i].size()));
        std::fwrite(outputs[i].data(), 1, outputs[i].size(), out);
    }
    std::fclose(out);
    std::printf("%.6f\n", ms);
    return 0;
}
