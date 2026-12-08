// Times the intra library. Frame file: uint32 n, h, w, quality, then raw RGB.
// Stream file, for decode: uint32 n, then repeated uint32 length + bytes.

#include "intra.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

bool read_all(FILE* fp, void* dst, size_t n) { return std::fread(dst, 1, n, fp) == n; }

uint32_t read_u32(FILE* fp) {
    uint32_t value = 0;
    if (!read_all(fp, &value, 4)) {
        std::fprintf(stderr, "short input\n");
        std::exit(1);
    }
    return value;
}

void write_u32(FILE* fp, uint32_t value) { std::fwrite(&value, 4, 1, fp); }

double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: intra_bench <frames.bin> <encode|decode> <out> [reps]\n");
        return 2;
    }
    std::string mode = argv[2];
    int reps = argc > 4 ? std::atoi(argv[4]) : 50;
    if (reps < 1) reps = 1;
    std::fprintf(stderr, "isa %s\n", intra_isa());

    FILE* in = std::fopen(argv[1], "rb");
    if (!in) {
        std::perror(argv[1]);
        return 1;
    }

    if (mode == "decode") {
        uint32_t n = read_u32(in);
        std::vector<std::vector<uint8_t>> coded(n);
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t len = read_u32(in);
            coded[i].resize(len);
            if (!read_all(in, coded[i].data(), len)) return 1;
        }
        std::fclose(in);
        std::vector<std::vector<uint8_t>> decoded(n);
        auto once = [&] {
            for (uint32_t i = 0; i < n; ++i) {
                int w = 0, h = 0;
                int cap = 4096 * 4096 * 3;
                decoded[i].resize(cap);
                int size = intra_decode(coded[i].data(), static_cast<int>(coded[i].size()), decoded[i].data(), cap, &w, &h);
                if (size < 0) {
                    std::fprintf(stderr, "decode failed\n");
                    std::exit(1);
                }
                decoded[i].resize(size);
            }
        };
        once();
        double t0 = now_ms();
        for (int rep = 0; rep < reps; ++rep) once();
        FILE* out = std::fopen(argv[3], "wb");
        write_u32(out, n);
        write_u32(out, static_cast<uint32_t>(decoded[0].size()));
        for (uint32_t i = 0; i < n; ++i) std::fwrite(decoded[i].data(), 1, decoded[i].size(), out);
        std::fclose(out);
        std::printf("%.6f\n", (now_ms() - t0) / (reps * static_cast<double>(n)));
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
    int cap = static_cast<int>(frame_bytes + 65536);
    std::vector<std::vector<uint8_t>> outputs(n, std::vector<uint8_t>(cap));
    std::vector<int> sizes(n);
    auto once = [&] {
        for (uint32_t i = 0; i < n; ++i) {
            sizes[i] = intra_encode(frames.data() + i * frame_bytes, static_cast<int>(w), static_cast<int>(h), static_cast<int>(quality), outputs[i].data(), cap);
            if (sizes[i] < 0) {
                std::fprintf(stderr, "encode failed\n");
                std::exit(1);
            }
        }
    };
    once();
    double t0 = now_ms();
    for (int rep = 0; rep < reps; ++rep) once();
    FILE* out = std::fopen(argv[3], "wb");
    write_u32(out, n);
    for (uint32_t i = 0; i < n; ++i) {
        write_u32(out, static_cast<uint32_t>(sizes[i]));
        std::fwrite(outputs[i].data(), 1, sizes[i], out);
    }
    std::fclose(out);
    std::printf("%.6f\n", (now_ms() - t0) / (reps * static_cast<double>(n)));
    return 0;
}
