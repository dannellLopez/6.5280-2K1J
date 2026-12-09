// Intra1 codec library. RGB to YCbCr, 4:4:4 (4:2:0 still decodes), 8x8 DCT, JPEG quant, zigzag RLE.
// Runtime ISA: AVX2 (8 blocks) on x86 that has it, NEON (4 blocks) on AArch64,
// otherwise one block at a time. The C API is native/intra.h.

#include "intra.h"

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
#include <map>
#include <queue>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <zlib.h>

namespace intra {

constexpr int kBlock = 8;
constexpr int kPad = 16;
constexpr int kSampling444 = 0;
constexpr int kSampling420 = 1;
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

// Inverse of the JFIF RGB-to-YCbCr matrix.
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

void build_dct(float* Tf) {
    for (int u = 0; u < 8; ++u) {
        double alpha = u == 0 ? 1.0 / std::sqrt(2.0) : 1.0;
        for (int x = 0; x < 8; ++x) {
            double v = 0.5 * alpha * std::cos((2 * x + 1) * u * 3.14159265358979323846 / 16.0);
            Tf[u * 8 + x] = static_cast<float>(v);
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
        throw std::runtime_error("truncated intra frame");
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
            if (offset + 3 > len) throw std::runtime_error("truncated intra frame");
            int run = buf[offset];
            int amplitude = (buf[offset + 1] << 8) | buf[offset + 2];
            if (amplitude >= 0x8000) amplitude -= 0x10000;
            offset += 3;
            if (run == 0 && amplitude == 0) break;
            i += run;
            if (i >= 64) {
                throw std::runtime_error("bad RLE run");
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

int align_up(int n) { return n + (kPad - n % kPad) % kPad; }
void block_counts(int h, int w, int sampling, int& luma, int& chroma);
bool huffman_encode_rows(const int16_t* rows, int nblocks, std::vector<uint8_t>& out);
void huffman_decode_rows(const uint8_t* data, int len, int& offset, int16_t* rows, int nblocks);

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
    int quality = 95;
    int sampling = kSampling444;
    float Tf[64]{};
    float inv_luma[64]{};
    float inv_chroma[64]{};
    double q_luma[64]{};
    double q_chroma[64]{};
    std::vector<float> y, cb, cr, cb2, cr2;
    std::vector<int16_t> zz;
    Pool* pool = nullptr;

    explicit Encoder(int q, int sampling_ = kSampling444) : quality(clamp_quality(q)), sampling(sampling_) {
        build_dct(Tf);
        const int* chroma_base = sampling == kSampling420 ? kChromaQ : kLumaQ;
        for (int i = 0; i < 64; ++i) {
            q_luma[i] = scale_q(kLumaQ[i], quality);
            q_chroma[i] = scale_q(chroma_base[i], quality);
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
        if (sampling != kSampling420) return;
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

    // DCT/quantize into zz. When out != nullptr, also emit a raw RLE intra packet.
    void encode(const uint8_t* rgb, int h, int w, std::vector<uint8_t>* out) {
        int ph = align_up(h), pw = align_up(w);
        int luma_blocks = 0, chroma_blocks = 0;
        block_counts(h, w, sampling, luma_blocks, chroma_blocks);
        zz.resize((luma_blocks + 2 * chroma_blocks) * 64);
        y.resize(ph * pw);
        cb.resize(ph * pw);
        cr.resize(ph * pw);
        if (sampling == kSampling420) {
            cb2.resize((ph / 2) * (pw / 2));
            cr2.resize(cb2.size());
        }
        BandJob job{this, rgb, h, w, ph, pw};
        if (pool) pool->parallel(encode_band, &job);
        else encode_band(0, 1, &job);
        if (!out) return;
        out->clear();
        out->reserve(256 * 1024);
        out->insert(out->end(), {'C', 'P', 'A', 'C', 1, static_cast<uint8_t>(sampling), static_cast<uint8_t>(quality)});
        out->push_back(static_cast<uint8_t>(w >> 8));
        out->push_back(static_cast<uint8_t>(w & 255));
        out->push_back(static_cast<uint8_t>(h >> 8));
        out->push_back(static_cast<uint8_t>(h & 255));
        rle_plane(zz.data(), luma_blocks, *out);
        rle_plane(zz.data() + luma_blocks * 64, chroma_blocks, *out);
        rle_plane(zz.data() + (luma_blocks + chroma_blocks) * 64, chroma_blocks, *out);
    }

    void encode(const uint8_t* rgb, int h, int w, std::vector<uint8_t>& out) {
        encode(rgb, h, w, &out);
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
    QuantJob luma{enc->y.data(), job->pw, luma_bw, luma_blocks, enc->Tf, enc->inv_luma, enc->zz.data()};
    quant_range(luma, b0 * 2 * luma_bw, b1 * 2 * luma_bw);
    int16_t* cbz = enc->zz.data() + luma_blocks * 64;
    if (enc->sampling == kSampling420) {
        int chroma_bw = job->pw / 16;
        int chroma_blocks = (job->ph / 16) * chroma_bw;
        int16_t* crz = cbz + chroma_blocks * 64;
        QuantJob cb{enc->cb2.data(), job->pw / 2, chroma_bw, chroma_blocks, enc->Tf, enc->inv_chroma, cbz};
        QuantJob cr{enc->cr2.data(), job->pw / 2, chroma_bw, chroma_blocks, enc->Tf, enc->inv_chroma, crz};
        quant_range(cb, b0 * chroma_bw, b1 * chroma_bw);
        quant_range(cr, b0 * chroma_bw, b1 * chroma_bw);
    } else {
        int16_t* crz = cbz + luma_blocks * 64;
        QuantJob cb{enc->cb.data(), job->pw, luma_bw, luma_blocks, enc->Tf, enc->inv_chroma, cbz};
        QuantJob cr{enc->cr.data(), job->pw, luma_bw, luma_blocks, enc->Tf, enc->inv_chroma, crz};
        quant_range(cb, b0 * 2 * luma_bw, b1 * 2 * luma_bw);
        quant_range(cr, b0 * 2 * luma_bw, b1 * 2 * luma_bw);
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
    int sampling;
};

inline float chroma_sample(const DecodeJob* job, const float* plane, int row, int col) {
    if (job->sampling == kSampling444) return plane[row * job->pw + col];
    return plane[(row / 2) * (job->pw / 2) + (col / 2)];
}

void write_rgb(const DecodeJob* job, int row0, int row1);

void decode_band(int tid, int nth, void* ctx) {
    auto* job = static_cast<DecodeJob*>(ctx);
    int bands = job->ph / 16;
    int b0 = bands * tid / nth;
    int b1 = bands * (tid + 1) / nth;
    if (b0 == b1) return;
    int luma_bw = job->pw / 8;
    int luma_blocks = (job->ph / 8) * luma_bw;
    idct_range(job->zz, luma_bw, b0 * 2 * luma_bw, b1 * 2 * luma_bw, job->qy, job->T, job->y, job->pw);
    if (job->sampling == kSampling420) {
        int chroma_bw = job->pw / 16;
        int chroma_blocks = (job->ph / 16) * chroma_bw;
        idct_range(job->zz + luma_blocks * 64, chroma_bw, b0 * chroma_bw, b1 * chroma_bw, job->qc, job->T, job->c2, job->pw / 2);
        idct_range(job->zz + (luma_blocks + chroma_blocks) * 64, chroma_bw, b0 * chroma_bw, b1 * chroma_bw, job->qc, job->T, job->r2, job->pw / 2);
    } else {
        idct_range(job->zz + luma_blocks * 64, luma_bw, b0 * 2 * luma_bw, b1 * 2 * luma_bw, job->qc, job->T, job->c2, job->pw);
        idct_range(job->zz + 2 * luma_blocks * 64, luma_bw, b0 * 2 * luma_bw, b1 * 2 * luma_bw, job->qc, job->T, job->r2, job->pw);
    }
    write_rgb(job, b0 * 16, std::min(b1 * 16, job->h));
}

inline int clip_u8(float value) {
    int rounded = round_even(value);
    if (rounded < 0) return 0;
    if (rounded > 255) return 255;
    return rounded;
}

void write_rgb_scalar(const DecodeJob* job, int row0, int row1) {
    for (int row = row0; row < row1; ++row) {
        const float* yrow = job->y + row * job->pw;
        uint8_t* dst = job->rgb + row * job->w * 3;
        for (int col = 0; col < job->w; ++col) {
            float Y = yrow[col];
            float Cb = chroma_sample(job, job->c2, row, col) - 128.f;
            float Cr = chroma_sample(job, job->r2, row, col) - 128.f;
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
    for (int row = row0; row < row1; ++row) {
        const float* yrow = job->y + row * job->pw;
        uint8_t* dst = job->rgb + row * job->w * 3;
        int col = 0;
        for (; col + 8 <= job->w; col += 8) {
            alignas(32) float cb_l[8], cr_l[8];
            for (int i = 0; i < 8; ++i) {
                cb_l[i] = chroma_sample(job, job->c2, row, col + i);
                cr_l[i] = chroma_sample(job, job->r2, row, col + i);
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
            float Cb = chroma_sample(job, job->c2, row, col) - 128.f;
            float Cr = chroma_sample(job, job->r2, row, col) - 128.f;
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
    for (int row = row0; row < row1; ++row) {
        const float* yrow = job->y + row * job->pw;
        uint8_t* dst = job->rgb + row * job->w * 3;
        int col = 0;
        for (; col + 4 <= job->w; col += 4) {
            alignas(16) float cb_l[4], cr_l[4];
            for (int i = 0; i < 4; ++i) {
                cb_l[i] = chroma_sample(job, job->c2, row, col + i);
                cr_l[i] = chroma_sample(job, job->r2, row, col + i);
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
            float Cb = chroma_sample(job, job->c2, row, col) - 128.f;
            float Cr = chroma_sample(job, job->r2, row, col) - 128.f;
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

void render_coeffs(Encoder& enc, const int16_t* zz, int w, int h, int sampling, std::vector<uint8_t>& rgb) {
    int ph = align_up(h), pw = align_up(w);
    bool full = sampling != kSampling420;
    static std::vector<float> y, c2, r2;
    static float qf_l[64], qf_c[64];
    static int cached_q = -1;
    static int cached_sampling = -1;
    if (cached_q != enc.quality || cached_sampling != sampling) {
        for (int i = 0; i < 64; ++i) {
            qf_l[i] = static_cast<float>(enc.q_luma[i]);
            qf_c[i] = static_cast<float>(enc.q_chroma[i]);
        }
        cached_q = enc.quality;
        cached_sampling = sampling;
    }
    y.resize(ph * pw);
    int ch = full ? ph : ph / 2;
    int cw = full ? pw : pw / 2;
    c2.resize(ch * cw);
    r2.resize(c2.size());
    rgb.resize(h * w * 3);
    DecodeJob djob{enc.Tf, qf_l, qf_c, const_cast<int16_t*>(zz), y.data(), c2.data(), r2.data(), rgb.data(), h, w, ph, pw, sampling};
    if (g_pool) g_pool->parallel(decode_band, &djob);
    else decode_band(0, 1, &djob);
}

void decode_f32(Encoder& enc, const uint8_t* data, int len, std::vector<uint8_t>& rgb) {
    if (len < 11 || std::memcmp(data, "CPAC", 4) != 0 || (data[4] != 1 && data[4] != 3) || (data[5] != kSampling444 && data[5] != kSampling420)) {
        throw std::runtime_error("not an intra1 frame");
    }
    int w = (data[7] << 8) | data[8];
    int h = (data[9] << 8) | data[10];
    int luma = 0, chroma = 0;
    block_counts(h, w, data[5], luma, chroma);
    int blocks = luma + 2 * chroma;
    std::vector<int16_t> zz(static_cast<size_t>(blocks) * 64);
    int offset = 11;
    if (data[4] == 1) {
        offset = rle_decode(data, len, offset, luma, zz.data());
        offset = rle_decode(data, len, offset, chroma, zz.data() + luma * 64);
        offset = rle_decode(data, len, offset, chroma, zz.data() + (luma + chroma) * 64);
    } else {
        huffman_decode_rows(data, len, offset, zz.data(), blocks);
    }
    if (offset != len) throw std::runtime_error("trailing bytes in intra frame");
    render_coeffs(enc, zz.data(), w, h, data[5], rgb);
}

int mag_bits(int value) {
    if (value < 0) value = -value;
    int bits = 0;
    while (value > 0) {
        value >>= 1;
        ++bits;
    }
    return bits;
}

int extra_bits(int value, int size) {
    if (size == 0) return 0;
    if (value < 0) return value + (1 << size) - 1;
    return value;
}

int value_from_extra(int extra, int size) {
    if (size == 0) return 0;
    if (extra < (1 << (size - 1))) return extra - (1 << size) + 1;
    return extra;
}

struct BitWriter {
    std::vector<uint8_t> bytes;
    uint32_t acc = 0;
    int nbits = 0;
    void put(uint32_t code, int len) {
        for (int i = len - 1; i >= 0; --i) {
            acc = (acc << 1) | ((code >> i) & 1u);
            if (++nbits == 8) {
                bytes.push_back(static_cast<uint8_t>(acc & 0xff));
                acc = 0;
                nbits = 0;
            }
        }
    }
    void flush() {
        if (nbits == 0) return;
        bytes.push_back(static_cast<uint8_t>((acc << (8 - nbits)) & 0xff));
        nbits = 0;
    }
};

struct BitReader {
    const uint8_t* data;
    int len;
    int pos;
    int acc = 0;
    int nbits = 0;
    int bit() {
        if (nbits == 0) {
            if (pos >= len) throw std::runtime_error("truncated intra frame");
            acc = data[pos++];
            nbits = 8;
        }
        --nbits;
        return (acc >> nbits) & 1;
    }
    int bits(int n) {
        int value = 0;
        for (int i = 0; i < n; ++i) value = (value << 1) | bit();
        return value;
    }
};

struct HuffTable {
    int mincode[17]{};
    int maxcode[17]{};
    int valptr[17]{};
    std::vector<int> symbols;
    std::vector<uint16_t> code;
    std::vector<uint8_t> len;
    int max_symbol = 0;
};

bool build_huffman(const std::map<int, int>& freq, HuffTable& table) {
    if (freq.empty()) return false;
    struct Node { int freq, seq, sym, left, right; };
    struct Ref { int freq, seq, index; };
    auto cmp = [](const Ref& a, const Ref& b) {
        if (a.freq != b.freq) return a.freq > b.freq;
        return a.seq > b.seq;
    };
    std::priority_queue<Ref, std::vector<Ref>, decltype(cmp)> heap(cmp);
    std::vector<Node> nodes;
    int seq = 0;
    for (const auto& item : freq) {
        nodes.push_back({item.second, seq, item.first, -1, -1});
        heap.push({item.second, seq, static_cast<int>(nodes.size()) - 1});
        ++seq;
    }
    std::map<int, int> lengths;
    if (nodes.size() == 1) {
        lengths[nodes[0].sym] = 1;
    } else {
        while (heap.size() > 1) {
            Ref a = heap.top(); heap.pop();
            Ref b = heap.top(); heap.pop();
            nodes.push_back({a.freq + b.freq, seq, -1, a.index, b.index});
            heap.push({a.freq + b.freq, seq, static_cast<int>(nodes.size()) - 1});
            ++seq;
        }
        std::vector<std::pair<int, int>> stack{{heap.top().index, 0}};
        while (!stack.empty()) {
            auto [index, depth] = stack.back();
            stack.pop_back();
            if (nodes[index].left < 0) {
                lengths[nodes[index].sym] = std::max(depth, 1);
            } else {
                stack.push_back({nodes[index].left, depth + 1});
                stack.push_back({nodes[index].right, depth + 1});
            }
        }
    }
    std::vector<std::pair<int, int>> ordered;
    for (const auto& item : lengths) {
        if (item.second > 16) return false;
        ordered.push_back({item.second, item.first});
    }
    std::sort(ordered.begin(), ordered.end());
    int counts[17] = {};
    for (const auto& item : ordered) ++counts[item.first];
    int code = 0;
    size_t at = 0;
    table.code.assign(table.max_symbol + 1, 0);
    table.len.assign(table.max_symbol + 1, 0);
    table.symbols.clear();
    for (int len = 1; len <= 16; ++len) {
        table.mincode[len] = code;
        table.maxcode[len] = counts[len] ? code + counts[len] - 1 : -1;
        table.valptr[len] = static_cast<int>(table.symbols.size());
        for (int i = 0; i < counts[len]; ++i, ++at) {
            int sym = ordered[at].second;
            table.symbols.push_back(sym);
            if (sym > table.max_symbol) return false;
            table.code[sym] = static_cast<uint16_t>(code);
            table.len[sym] = static_cast<uint8_t>(len);
            ++code;
        }
        code <<= 1;
    }
    return true;
}

void write_table(std::vector<uint8_t>& out, const HuffTable& table, bool wide) {
    int counts[17] = {};
    for (int sym = 0; sym <= table.max_symbol; ++sym)
        if (table.len[sym]) ++counts[table.len[sym]];
    for (int len = 1; len <= 16; ++len) out.push_back(static_cast<uint8_t>(counts[len]));
    for (int sym : table.symbols) {
        if (wide) {
            out.push_back(static_cast<uint8_t>(sym >> 8));
            out.push_back(static_cast<uint8_t>(sym & 0xff));
        } else {
            out.push_back(static_cast<uint8_t>(sym));
        }
    }
}

HuffTable read_table(const uint8_t* data, int len, int& offset, bool wide, int max_symbol) {
    if (offset + 16 > len) throw std::runtime_error("truncated intra frame");
    int counts[17] = {};
    int total = 0;
    for (int i = 1; i <= 16; ++i) {
        counts[i] = data[offset++];
        total += counts[i];
    }
    int width = wide ? 2 : 1;
    if (offset + total * width > len) throw std::runtime_error("truncated intra frame");
    std::vector<int> symbols(total);
    for (int i = 0; i < total; ++i) {
        int sym = data[offset++];
        if (wide) sym = (sym << 8) | data[offset++];
        symbols[i] = sym;
    }
    HuffTable table;
    table.max_symbol = max_symbol;
    table.symbols = symbols;
    table.code.assign(max_symbol + 1, 0);
    table.len.assign(max_symbol + 1, 0);
    int code = 0;
    int at = 0;
    for (int len = 1; len <= 16; ++len) {
        table.mincode[len] = code;
        table.maxcode[len] = counts[len] ? code + counts[len] - 1 : -1;
        table.valptr[len] = at;
        for (int i = 0; i < counts[len]; ++i) {
            int sym = symbols[at++];
            if (sym < 0 || sym > max_symbol) throw std::runtime_error("bad huffman table");
            table.code[sym] = static_cast<uint16_t>(code++);
            table.len[sym] = static_cast<uint8_t>(len);
        }
        code <<= 1;
    }
    return table;
}

int read_symbol(BitReader& reader, const HuffTable& table) {
    int code = 0;
    for (int len = 1; len <= 16; ++len) {
        code = (code << 1) | reader.bit();
        if (table.maxcode[len] >= 0 && code <= table.maxcode[len]) {
            int index = table.valptr[len] + code - table.mincode[len];
            return table.symbols[index];
        }
    }
    throw std::runtime_error("bad huffman code");
}

bool huffman_encode_rows(const int16_t* rows, int nblocks, std::vector<uint8_t>& out) {
    if (nblocks <= 0) return false;
    std::map<int, int> dc_freq, ac_freq;
    int prev = 0;
    for (int b = 0; b < nblocks; ++b) {
        const int16_t* row = rows + b * 64;
        int delta = row[0] - prev;
        prev = row[0];
        int dc_size = mag_bits(delta);
        if (dc_size > 15) return false;
        ++dc_freq[dc_size];
        int i = 1;
        bool eob = false;
        while (i < 64) {
            int run = 0;
            while (i < 64 && row[i] == 0) { ++run; ++i; }
            if (i == 64) { ++ac_freq[0]; eob = true; break; }
            ++ac_freq[run * 16 + mag_bits(row[i])];
            ++i;
        }
        if (!eob && i >= 64) {
            // Coefficient 63 was nonzero, so there is no end-of-block symbol.
        }
    }
    HuffTable dc, ac;
    dc.max_symbol = 15;
    ac.max_symbol = 63 * 16 + 15;
    if (!build_huffman(dc_freq, dc) || !build_huffman(ac_freq, ac)) return false;
    write_table(out, dc, false);
    write_table(out, ac, true);
    BitWriter bits;
    prev = 0;
    for (int b = 0; b < nblocks; ++b) {
        const int16_t* row = rows + b * 64;
        int delta = row[0] - prev;
        prev = row[0];
        int size = mag_bits(delta);
        bits.put(dc.code[size], dc.len[size]);
        if (size) bits.put(extra_bits(delta, size), size);
        int i = 1;
        while (i < 64) {
            int run = 0;
            while (i < 64 && row[i] == 0) { ++run; ++i; }
            if (i == 64) { bits.put(ac.code[0], ac.len[0]); break; }
            int sym = run * 16 + mag_bits(row[i]);
            bits.put(ac.code[sym], ac.len[sym]);
            bits.put(extra_bits(row[i], mag_bits(row[i])), mag_bits(row[i]));
            ++i;
        }
    }
    bits.flush();
    out.insert(out.end(), bits.bytes.begin(), bits.bytes.end());
    return true;
}

void huffman_decode_rows(const uint8_t* data, int len, int& offset, int16_t* rows, int nblocks) {
    HuffTable dc = read_table(data, len, offset, false, 15);
    HuffTable ac = read_table(data, len, offset, true, 63 * 16 + 15);
    BitReader reader{data, len, offset, 0, 0};
    int prev = 0;
    for (int b = 0; b < nblocks; ++b) {
        int16_t* row = rows + b * 64;
        std::memset(row, 0, 64 * sizeof(int16_t));
        int size = read_symbol(reader, dc);
        int delta = value_from_extra(size ? reader.bits(size) : 0, size);
        prev += delta;
        row[0] = static_cast<int16_t>(prev);
        int i = 1;
        while (i < 64) {
            int sym = read_symbol(reader, ac);
            if (sym == 0) break;
            int run = sym / 16;
            int amp_size = sym % 16;
            i += run;
            if (i >= 64 || amp_size == 0) throw std::runtime_error("bad huffman run");
            row[i] = static_cast<int16_t>(value_from_extra(reader.bits(amp_size), amp_size));
            ++i;
        }
    }
    offset = reader.pos;
}

void write_header(std::vector<uint8_t>& out, int version, int quality, int w, int h, int sampling = kSampling444) {
    out.insert(out.end(), {'C', 'P', 'A', 'C', static_cast<uint8_t>(version), static_cast<uint8_t>(sampling), static_cast<uint8_t>(quality)});
    out.push_back(static_cast<uint8_t>(w >> 8));
    out.push_back(static_cast<uint8_t>(w & 255));
    out.push_back(static_cast<uint8_t>(h >> 8));
    out.push_back(static_cast<uint8_t>(h & 255));
}

constexpr int kBlockDiffL1 = 0;
constexpr int kHuffmanBusyBlocks = 48;
static int block_l1(const int16_t* a, const int16_t* b) {
    int sum = 0;
    for (int i = 0; i < 64; ++i) sum += std::abs(static_cast<int>(a[i]) - static_cast<int>(b[i]));
    return sum;
}

// Marks blocks that differ by more than l1_thresh. Near-equal blocks are forced
// back to ref so the encoder reference matches the decoder. Optionally appends
// raw RLE for changed blocks (interleaved mask+RLE). Returns changed count.
int append_changed(std::vector<uint8_t>& out, int16_t* cur, const int16_t* ref, int nblocks,
                   bool write_rle = true, int l1_thresh = kBlockDiffL1) {
    int mask_bytes = (nblocks + 7) / 8;
    size_t mask_at = out.size();
    out.resize(mask_at + mask_bytes, 0);
    std::vector<int16_t> changed;
    for (int i = 0; i < nblocks; ++i) {
        if (block_l1(cur + i * 64, ref + i * 64) <= l1_thresh) {
            std::memcpy(cur + i * 64, ref + i * 64, 64 * sizeof(int16_t));
            continue;
        }
        out[mask_at + i / 8] = static_cast<uint8_t>(out[mask_at + i / 8] | (1u << (i % 8)));
        changed.insert(changed.end(), cur + i * 64, cur + i * 64 + 64);
    }
    if (write_rle && !changed.empty()) rle_plane(changed.data(), static_cast<int>(changed.size() / 64), out);
    return static_cast<int>(changed.size() / 64);
}

void apply_changed(const uint8_t* data, int len, int& offset, int16_t* plane, int nblocks) {
    int mask_bytes = (nblocks + 7) / 8;
    if (offset + mask_bytes > len) throw std::runtime_error("truncated intra frame");
    const uint8_t* mask = data + offset;
    offset += mask_bytes;
    int changed = 0;
    for (int i = 0; i < nblocks; ++i)
        if (mask[i / 8] & (1u << (i % 8))) ++changed;
    if (changed == 0) return;
    std::vector<int16_t> coeffs(static_cast<size_t>(changed) * 64);
    offset = rle_decode(data, len, offset, changed, coeffs.data());
    int at = 0;
    for (int i = 0; i < nblocks; ++i) {
        if ((mask[i / 8] & (1u << (i % 8))) == 0) continue;
        std::memcpy(plane + i * 64, coeffs.data() + at * 64, 64 * sizeof(int16_t));
        ++at;
    }
}

void block_counts(int h, int w, int sampling, int& luma, int& chroma) {
    int ph = align_up(h), pw = align_up(w);
    luma = (ph / 8) * (pw / 8);
    chroma = sampling == kSampling420 ? (ph / 16) * (pw / 16) : luma;
}

struct Stream {
    Encoder* enc = nullptr;
    int quality = -1;
    int width = 0;
    int height = 0;
    std::vector<int16_t> ref;
    int ref_quality = -1;
    bool have = false;
    int frame_index = 0;
    int keyframe_interval = 15;
    bool palette_mode = false;
    bool pal_have = false;
    int pal_width = 0;
    int pal_height = 0;
    std::vector<uint8_t> pal_colors;
    std::vector<uint8_t> pal_ref_idx;
    ~Stream() { delete enc; }

    void use_quality(int q, int sampling = kSampling444) {
        q = clamp_quality(q);
        if (sampling != kSampling420) sampling = kSampling444;
        if (enc != nullptr && quality == q && enc->sampling == sampling) return;
        delete enc;
        enc = new Encoder(q, sampling);
        enc->pool = g_pool;
        quality = q;
    }
};

bool build_palette(const uint8_t* rgb, int n_pixels,
                   const std::vector<uint8_t>* seed_colors,
                   std::vector<uint8_t>& out_colors,
                   std::vector<uint8_t>& out_idx) {
    uint32_t keys[1024];
    uint8_t vals[1024];
    std::memset(keys, 0xFF, sizeof(keys));
    out_colors.clear();
    int num_colors = 0;

    if (seed_colors != nullptr) {
        int seed_count = static_cast<int>(seed_colors->size() / 3);
        if (seed_count > 256) return false;
        out_colors.reserve(256 * 3);
        for (int i = 0; i < seed_count; ++i) {
            uint8_t r = (*seed_colors)[3 * i];
            uint8_t g = (*seed_colors)[3 * i + 1];
            uint8_t b = (*seed_colors)[3 * i + 2];
            uint32_t key = (static_cast<uint32_t>(r) << 16) | (static_cast<uint32_t>(g) << 8) | b;
            uint32_t slot = (key * 2654435761u) >> 22;
            while (keys[slot] != 0xFFFFFFFFu && keys[slot] != key) slot = (slot + 1u) & 1023u;
            if (keys[slot] == 0xFFFFFFFFu) {
                keys[slot] = key;
                vals[slot] = static_cast<uint8_t>(num_colors++);
                out_colors.push_back(r);
                out_colors.push_back(g);
                out_colors.push_back(b);
            }
        }
    }

    out_idx.resize(static_cast<size_t>(n_pixels));
    for (int i = 0; i < n_pixels; ++i) {
        uint8_t r = rgb[3 * i];
        uint8_t g = rgb[3 * i + 1];
        uint8_t b = rgb[3 * i + 2];
        uint32_t key = (static_cast<uint32_t>(r) << 16) | (static_cast<uint32_t>(g) << 8) | b;
        uint32_t slot = (key * 2654435761u) >> 22;
        while (keys[slot] != 0xFFFFFFFFu && keys[slot] != key) slot = (slot + 1u) & 1023u;
        if (keys[slot] == 0xFFFFFFFFu) {
            if (num_colors == 256) return false;
            keys[slot] = key;
            vals[slot] = static_cast<uint8_t>(num_colors++);
            out_colors.push_back(r);
            out_colors.push_back(g);
            out_colors.push_back(b);
        }
        out_idx[static_cast<size_t>(i)] = vals[slot];
    }
    return num_colors >= 1;
}

int decode_palette_frame(const uint8_t* data, int data_len, int w, int h, bool is_inter,
                         std::vector<uint8_t>* ref_idx, uint8_t* rgb) {
    if (data_len < 12) return -1;
    int num_colors = static_cast<int>(data[11]) + 1;
    int pal_bytes = num_colors * 3;
    if (data_len < 12 + pal_bytes) return -1;
    const uint8_t* pal = data + 12;
    const int n_pixels = w * h;
    std::vector<uint8_t> buf(static_cast<size_t>(n_pixels));
    uLongf decoded_size = static_cast<uLongf>(n_pixels);
    if (uncompress(buf.data(), &decoded_size, data + 12 + pal_bytes,
                   static_cast<uLong>(data_len - 12 - pal_bytes)) != Z_OK
        || static_cast<int>(decoded_size) != n_pixels) {
        return -1;
    }
    if (is_inter) {
        if (!ref_idx || static_cast<int>(ref_idx->size()) != n_pixels) return -1;
        for (int i = 0; i < n_pixels; ++i) {
            uint8_t c = (*ref_idx)[static_cast<size_t>(i)] ^ buf[static_cast<size_t>(i)];
            if (c >= num_colors) return -1;
            (*ref_idx)[static_cast<size_t>(i)] = c;
            rgb[3 * i] = pal[3 * c];
            rgb[3 * i + 1] = pal[3 * c + 1];
            rgb[3 * i + 2] = pal[3 * c + 2];
        }
    } else {
        for (int i = 0; i < n_pixels; ++i) {
            uint8_t c = buf[static_cast<size_t>(i)];
            if (c >= num_colors) return -1;
            rgb[3 * i] = pal[3 * c];
            rgb[3 * i + 1] = pal[3 * c + 1];
            rgb[3 * i + 2] = pal[3 * c + 2];
        }
        if (ref_idx) *ref_idx = std::move(buf);
    }
    return n_pixels * 3;
}

struct NativeCodec {
    Pool* pool = nullptr;
    Encoder* enc = nullptr;
    int quality = -1;
    ~NativeCodec() {
        delete enc;
        g_pool = nullptr;
        delete pool;
    }
};

NativeCodec& native_codec() {
    static NativeCodec codec;
    return codec;
}

void native_prepare(int quality, int sampling = kSampling444) {
    NativeCodec& codec = native_codec();
    if (codec.pool == nullptr) {
        select_isa();
        int threads = 1;
        if (const char* env = std::getenv("INTRA_THREADS")) threads = std::max(1, std::atoi(env));
        codec.pool = new Pool(threads);
        g_pool = threads > 1 ? codec.pool : nullptr;
        std::fprintf(stderr, "intra codec: %s (%d threads)\n", isa_name(), threads);
    }
    int q = clamp_quality(quality);
    if (sampling != kSampling420) sampling = kSampling444;
    if (codec.enc == nullptr || codec.quality != q || codec.enc->sampling != sampling) {
        delete codec.enc;
        codec.enc = new Encoder(q, sampling);
        codec.enc->pool = g_pool;
        codec.quality = q;
    }
}

}  // namespace

#if defined(_WIN32)
#define INTRA_EXPORT __declspec(dllexport)
#else
#define INTRA_EXPORT __attribute__((visibility("default")))
#endif

extern "C" {

INTRA_EXPORT int intra_encode(const uint8_t* rgb, int width, int height, int quality, uint8_t* out, int out_cap) {
    try {
        if (!rgb || !out || width < 1 || height < 1 || out_cap < 1) return -1;
        // Default stream/stateless encode: 4:4:4 + Huffman intra (one path).
        intra::native_prepare(quality, intra::kSampling444);
        intra::native_codec().enc->encode(rgb, height, width, nullptr);
        const int16_t* zz = intra::native_codec().enc->zz.data();
        int luma = 0, chroma = 0;
        intra::block_counts(height, width, intra::kSampling444, luma, chroma);
        int q = intra::clamp_quality(quality);
        std::vector<uint8_t> encoded;
        intra::write_header(encoded, 3, q, width, height, intra::kSampling444);
        if (!intra::huffman_encode_rows(zz, luma + 2 * chroma, encoded)) {
            encoded.clear();
            intra::native_codec().enc->encode(rgb, height, width, &encoded);
        }
        if (static_cast<int>(encoded.size()) > out_cap) return -1;
        std::memcpy(out, encoded.data(), encoded.size());
        return static_cast<int>(encoded.size());
    } catch (const std::exception&) {
        return -1;
    }
}

INTRA_EXPORT int intra_encode_pixel_exact(const uint8_t* rgb, int width, int height, uint8_t* out, int out_cap) {
    constexpr int header_size = 11;
    if (!rgb || !out || width < 1 || width > 4096 || height < 1 || height > 4096 || out_cap <= header_size)
        return -1;
    const uint8_t header[] = {
        'C', 'P', 'A', 'C', 5, intra::kSampling444, 95,
        static_cast<uint8_t>(width >> 8), static_cast<uint8_t>(width & 255),
        static_cast<uint8_t>(height >> 8), static_cast<uint8_t>(height & 255),
    };
    uLongf payload_size = out_cap - header_size;
    if (compress2(out + header_size, &payload_size, rgb, width * height * 3, 1) != Z_OK)
        return -1;
    std::memcpy(out, header, header_size);
    return header_size + static_cast<int>(payload_size);
}

INTRA_EXPORT int intra_decode(const uint8_t* data, int data_len, uint8_t* rgb, int rgb_cap, int* width, int* height) {
    try {
        if (!data || data_len < 11 || !rgb || !width || !height) return -1;
        if (std::memcmp(data, "CPAC", 4) != 0) return -1;
        int w = (data[7] << 8) | data[8];
        int h = (data[9] << 8) | data[10];
        if (w < 1 || w > 4096 || h < 1 || h > 4096) return -1;
        if (rgb_cap < w * h * 3) return -1;
        if (data[4] == 5) {
            if (data[5] != intra::kSampling444 || data[6] != 95) return -1;
            const int expected = w * h * 3;
            uLongf decoded_size = expected;
            if (uncompress(rgb, &decoded_size, data + 11, data_len - 11) != Z_OK || decoded_size != expected)
                return -1;
            *width = w;
            *height = h;
            return expected;
        }
        if (data[4] == 6) {
            int decoded_bytes = intra::decode_palette_frame(data, data_len, w, h, false, nullptr, rgb);
            if (decoded_bytes < 0) return -1;
            *width = w;
            *height = h;
            return decoded_bytes;
        }
        intra::native_prepare(data[6], data[5]);
        std::vector<uint8_t> decoded;
        intra::decode_f32(*intra::native_codec().enc, data, data_len, decoded);
        if (static_cast<int>(decoded.size()) != w * h * 3) return -1;
        std::memcpy(rgb, decoded.data(), decoded.size());
        *width = w;
        *height = h;
        return static_cast<int>(decoded.size());
    } catch (const std::exception&) {
        return -1;
    }
}

INTRA_EXPORT const char* intra_isa(void) {
    intra::native_prepare(80);
    return intra::isa_name();
}

INTRA_EXPORT intra_stream* intra_stream_create(int keyframe_interval) {
    try {
        intra::native_prepare(80);
        auto* stream = new intra::Stream();
        stream->keyframe_interval = keyframe_interval < 0 ? 0 : keyframe_interval;
        if (const char* env = std::getenv("INTRA_PALETTE")) {
            stream->palette_mode = (std::atoi(env) != 0);
        }
        stream->use_quality(80);
        return reinterpret_cast<intra_stream*>(stream);
    } catch (const std::exception&) {
        return nullptr;
    }
}

INTRA_EXPORT void intra_stream_set_palette(intra_stream* handle, int enabled) {
    if (!handle) return;
    auto* stream = reinterpret_cast<intra::Stream*>(handle);
    stream->palette_mode = (enabled != 0);
}

INTRA_EXPORT void intra_stream_destroy(intra_stream* stream) {
    delete reinterpret_cast<intra::Stream*>(stream);
}

INTRA_EXPORT int intra_stream_encode(intra_stream* handle, const uint8_t* rgb, int width, int height, int quality, uint8_t* out, int out_cap) {
    try {
        if (!handle || !rgb || !out || width < 1 || height < 1 || out_cap < 1) return -1;
        auto* stream = reinterpret_cast<intra::Stream*>(handle);
        const int sampling = intra::kSampling444;
        intra::native_prepare(quality, sampling);
        stream->use_quality(quality, sampling);
        int luma = 0, chroma = 0;
        intra::block_counts(height, width, sampling, luma, chroma);
        int blocks = luma + 2 * chroma;
        int q = intra::clamp_quality(quality);
        stream->frame_index += 1;
        bool force_intra = false;
        if (stream->keyframe_interval == 1) {
            force_intra = true;
        } else if (stream->keyframe_interval > 1) {
            force_intra = (stream->frame_index % stream->keyframe_interval) == 0;
        }

        if (stream->palette_mode) {
            const int n_pixels = width * height;
            bool can_inter = !force_intra && stream->pal_have
                && stream->pal_width == width && stream->pal_height == height
                && static_cast<int>(stream->pal_ref_idx.size()) == n_pixels;
            std::vector<uint8_t> colors;
            std::vector<uint8_t> idx;
            bool ok = false;
            if (can_inter) {
                ok = intra::build_palette(rgb, n_pixels, &stream->pal_colors, colors, idx);
                if (!ok) {
                    can_inter = false;
                    ok = intra::build_palette(rgb, n_pixels, nullptr, colors, idx);
                }
            } else {
                ok = intra::build_palette(rgb, n_pixels, nullptr, colors, idx);
            }
            if (ok) {
                const int num_colors = static_cast<int>(colors.size() / 3);
                const int prefix = 12 + num_colors * 3;
                if (prefix >= out_cap) return -1;
                const uint8_t version = can_inter ? 7 : 6;
                out[0] = 'C'; out[1] = 'P'; out[2] = 'A'; out[3] = 'C';
                out[4] = version;
                out[5] = intra::kSampling444;
                out[6] = 95;
                out[7] = static_cast<uint8_t>(width >> 8);
                out[8] = static_cast<uint8_t>(width & 255);
                out[9] = static_cast<uint8_t>(height >> 8);
                out[10] = static_cast<uint8_t>(height & 255);
                out[11] = static_cast<uint8_t>(num_colors - 1);
                std::memcpy(out + 12, colors.data(), colors.size());

                const uint8_t* src_buf = idx.data();
                std::vector<uint8_t> delta;
                if (can_inter) {
                    delta.resize(static_cast<size_t>(n_pixels));
                    for (int i = 0; i < n_pixels; ++i) {
                        delta[static_cast<size_t>(i)] =
                            idx[static_cast<size_t>(i)] ^ stream->pal_ref_idx[static_cast<size_t>(i)];
                    }
                    src_buf = delta.data();
                }
                uLongf payload_size = static_cast<uLongf>(out_cap - prefix);
                if (compress2(out + prefix, &payload_size, src_buf, static_cast<uLong>(n_pixels), 1) == Z_OK) {
                    stream->pal_have = true;
                    stream->pal_width = width;
                    stream->pal_height = height;
                    stream->pal_colors = std::move(colors);
                    stream->pal_ref_idx = std::move(idx);
                    stream->have = false;
                    return prefix + static_cast<int>(payload_size);
                }
            }
            stream->pal_have = false;
        }
        const bool have_ref = !force_intra && stream->have && stream->width == width && stream->height == height
            && stream->ref_quality == q && static_cast<int>(stream->ref.size()) == blocks * 64;
        std::vector<uint8_t> chosen;
        stream->enc->encode(rgb, height, width, nullptr);
        int16_t* zz = stream->enc->zz.data();
        if (have_ref) {
            // First pass: classify + sync near-equal blocks; count changes (masks only).
            std::vector<uint8_t> masks;
            int n_changed = 0;
            n_changed += intra::append_changed(masks, zz, stream->ref.data(), luma, false);
            n_changed += intra::append_changed(masks, zz + luma * 64, stream->ref.data() + luma * 64, chroma, false);
            n_changed += intra::append_changed(masks, zz + (luma + chroma) * 64,
                                              stream->ref.data() + (luma + chroma) * 64, chroma, false);
            if (n_changed >= intra::kHuffmanBusyBlocks) {
                std::vector<int16_t> changed;
                // zz already synced by append_changed; collect via mask bits.
                size_t at = 0;
                auto take_masked = [&](int16_t* cur, int n) {
                    int nbytes = (n + 7) / 8;
                    const uint8_t* mask = masks.data() + at;
                    at += static_cast<size_t>(nbytes);
                    for (int i = 0; i < n; ++i) {
                        if ((mask[i / 8] & (1u << (i % 8))) == 0) continue;
                        changed.insert(changed.end(), cur + i * 64, cur + i * 64 + 64);
                    }
                };
                take_masked(zz, luma);
                take_masked(zz + luma * 64, chroma);
                take_masked(zz + (luma + chroma) * 64, chroma);
                intra::write_header(chosen, 4, q, width, height, sampling);
                chosen.insert(chosen.end(), masks.begin(), masks.end());
                if (changed.empty()
                    || !intra::huffman_encode_rows(changed.data(), static_cast<int>(changed.size() / 64), chosen)) {
                    chosen.clear();
                    intra::write_header(chosen, 2, q, width, height, sampling);
                    // Rebuild raw from already-synced zz / masks: rewrite with RLE.
                    // zz is synced; re-run append with write_rle using ref (exact match now for skips).
                    intra::append_changed(chosen, zz, stream->ref.data(), luma, true, 0);
                    intra::append_changed(chosen, zz + luma * 64, stream->ref.data() + luma * 64, chroma, true, 0);
                    intra::append_changed(chosen, zz + (luma + chroma) * 64,
                                         stream->ref.data() + (luma + chroma) * 64, chroma, true, 0);
                }
            } else {
                intra::write_header(chosen, 2, q, width, height, sampling);
                intra::append_changed(chosen, zz, stream->ref.data(), luma, true, 0);
                intra::append_changed(chosen, zz + luma * 64, stream->ref.data() + luma * 64, chroma, true, 0);
                intra::append_changed(chosen, zz + (luma + chroma) * 64,
                                     stream->ref.data() + (luma + chroma) * 64, chroma, true, 0);
            }
        } else {
            intra::write_header(chosen, 3, q, width, height, sampling);
            if (!intra::huffman_encode_rows(zz, blocks, chosen)) {
                chosen.clear();
                stream->enc->encode(rgb, height, width, &chosen);
            }
        }
        stream->ref.assign(zz, zz + blocks * 64);
        stream->have = true;
        stream->width = width;
        stream->height = height;
        stream->ref_quality = q;
        if (static_cast<int>(chosen.size()) > out_cap) return -1;
        std::memcpy(out, chosen.data(), chosen.size());
        return static_cast<int>(chosen.size());
    } catch (const std::exception&) {
        return -1;
    }
}

INTRA_EXPORT int intra_stream_decode(intra_stream* handle, const uint8_t* data, int data_len, uint8_t* rgb, int rgb_cap, int* width, int* height) {
    try {
        if (!handle || !data || data_len < 11 || !rgb || !width || !height) return -1;
        if (data[4] == 5) return intra_decode(data, data_len, rgb, rgb_cap, width, height);
        if (std::memcmp(data, "CPAC", 4) != 0 || (data[5] != 0 && data[5] != 1)) return -1;
        int version = data[4];
        int w = (data[7] << 8) | data[8];
        int h = (data[9] << 8) | data[10];
        if (w < 1 || h < 1) return -1;
        if (rgb_cap < w * h * 3) return -1;
        auto* stream = reinterpret_cast<intra::Stream*>(handle);
        if (version == 6 || version == 7) {
            bool is_inter = (version == 7);
            if (is_inter && (!stream->pal_have || stream->pal_width != w || stream->pal_height != h))
                return -1;
            int decoded_bytes = intra::decode_palette_frame(data, data_len, w, h, is_inter, &stream->pal_ref_idx, rgb);
            if (decoded_bytes < 0) return -1;
            stream->pal_have = true;
            stream->pal_width = w;
            stream->pal_height = h;
            stream->have = false;
            *width = w;
            *height = h;
            return decoded_bytes;
        }
        if (version < 1 || version > 4) return -1;
        int q = data[6];
        intra::native_prepare(q, data[5]);
        stream->use_quality(q, data[5]);
        int luma = 0, chroma = 0;
        intra::block_counts(h, w, data[5], luma, chroma);
        int blocks = luma + 2 * chroma;
        std::vector<int16_t> coeffs(static_cast<size_t>(blocks) * 64);
        int offset = 11;
        if (version == 1 || version == 3) {
            if (version == 1) {
                offset = intra::rle_decode(data, data_len, offset, luma, coeffs.data());
                offset = intra::rle_decode(data, data_len, offset, chroma, coeffs.data() + luma * 64);
                offset = intra::rle_decode(data, data_len, offset, chroma, coeffs.data() + (luma + chroma) * 64);
            } else {
                intra::huffman_decode_rows(data, data_len, offset, coeffs.data(), blocks);
            }
        } else {
            if (!stream->have || stream->width != w || stream->height != h || stream->ref_quality != intra::clamp_quality(q) || static_cast<int>(stream->ref.size()) != blocks * 64)
                return -1;
            coeffs = stream->ref;
            if (version == 2) {
                intra::apply_changed(data, data_len, offset, coeffs.data(), luma);
                intra::apply_changed(data, data_len, offset, coeffs.data() + luma * 64, chroma);
                intra::apply_changed(data, data_len, offset, coeffs.data() + (luma + chroma) * 64, chroma);
            } else {
                auto indices = [&](int n, std::vector<int>& which) {
                    int nbytes = (n + 7) / 8;
                    if (offset + nbytes > data_len) throw std::runtime_error("truncated intra frame");
                    const uint8_t* mask = data + offset;
                    offset += nbytes;
                    for (int i = 0; i < n; ++i)
                        if (mask[i / 8] & (1u << (i % 8))) which.push_back(i);
                };
                std::vector<int> y_at, cb_at, cr_at;
                indices(luma, y_at);
                indices(chroma, cb_at);
                indices(chroma, cr_at);
                int nchanged = static_cast<int>(y_at.size() + cb_at.size() + cr_at.size());
                std::vector<int16_t> rows(static_cast<size_t>(nchanged) * 64);
                if (nchanged) intra::huffman_decode_rows(data, data_len, offset, rows.data(), nchanged);
                int at = 0;
                auto scatter = [&](const std::vector<int>& which, int base) {
                    for (int index : which) {
                        std::memcpy(coeffs.data() + (base + index) * 64, rows.data() + at * 64, 64 * sizeof(int16_t));
                        ++at;
                    }
                };
                scatter(y_at, 0);
                scatter(cb_at, luma);
                scatter(cr_at, luma + chroma);
            }
        }
        if (offset != data_len) return -1;
        stream->ref = coeffs;
        stream->have = true;
        stream->width = w;
        stream->height = h;
        stream->ref_quality = intra::clamp_quality(q);
        std::vector<uint8_t> pixels;
        intra::render_coeffs(*stream->enc, coeffs.data(), w, h, data[5], pixels);
        if (static_cast<int>(pixels.size()) != w * h * 3) return -1;
        std::memcpy(rgb, pixels.data(), pixels.size());
        *width = w;
        *height = h;
        return static_cast<int>(pixels.size());
    } catch (const std::exception&) {
        return -1;
    }
}

}
