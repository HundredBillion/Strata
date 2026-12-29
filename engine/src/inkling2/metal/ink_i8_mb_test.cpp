// The INT8 verify kernels (STRATA_INK_I8_MB=1) against the one-row kernel, byte for byte, on random weights.
// Needs a GPU, not a model. Exits 77 (skipped) where the Metal 4 shader library does not build.
#include "ink_metal_embedded_shaders.h"
#include "mtl_rt.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

int main() {
    mtl::Context cx;
    std::string why;
    const int lib = cx.compile_try({}, std::string(ink_metal::kInkMetalIqGridsSrc) + "\n" + ink_metal::kInkMetalMppSrc, false, &why);
    if (lib < 0 || !cx.has_family_apple(10)) {
        std::printf("ink_i8_mb_test: skipped (needs an Apple10 GPU and Metal 4) %s\n", why.c_str());
        return 77;
    }
    const mtl::Pipeline mv1 = cx.pipeline(lib, "ink_mpp_mv1_i8");
    std::mt19937 rng(20261221);
    int bad = 0, checked = 0;
    // The engine's projections, then row counts that leave a partial group of 3, 24 and 32.
    const int shapes[][2] = {{6552, 2304}, {2304, 3072}, {1024, 2304}, {1056, 2304}, {1, 2304}, {2, 512}, {25, 2304}, {47, 528}, {100, 16}};
    for (const auto& s : shapes) {
        const int N = s[0], K = s[1];
        const size_t guard = 64;
        mtl::Buffer W = cx.alloc((size_t)N * K), S = cx.alloc((size_t)N * 4), X = cx.alloc(8ul * K * 4);
        mtl::Buffer ref = cx.alloc(8ul * N * 4), Y = cx.alloc((8ul * N + guard) * 4);
        for (size_t i = 0; i < (size_t)N * K; ++i) W.as<int8_t>()[i] = (int8_t)((int)(rng() % 255) - 127);
        for (int i = 0; i < N; ++i) S.as<float>()[i] = std::ldexp(1.0f + (rng() % 4096) / 4096.0f, -(int)(rng() % 12));
        // Magnitudes from 2^-12 to 2^11, so a different order of adding would show in the low bits.
        for (int i = 0; i < 8 * K; ++i) {
            const float m = std::ldexp(1.0f + (rng() % (1u << 23)) / float(1u << 23), (int)(rng() % 24) - 12);
            X.as<float>()[i] = (rng() & 1u) ? m : -m;
        }
        std::vector<mtl::Dispatch> one(8);
        for (int m = 0; m < 8; ++m) {
            one[m].p = &mv1;
            one[m].grid[0] = (uint32_t)((N + 31) / 32);
            one[m].tg[0] = 256;
            one[m].args = {mtl::Arg::B(W), mtl::Arg::B(S), mtl::Arg::B(X, (size_t)m * K * 4),
                           mtl::Arg::B(ref, (size_t)m * N * 4), mtl::Arg::V(N), mtl::Arg::V(K)};
        }
        cx.run_graph(one);
        for (int M = 2; M <= 8; ++M) {
            const mtl::Pipeline p = cx.pipeline(lib, "ink_mpp_mv_i8_mb" + std::to_string(M));
            std::memset(Y.ptr, 0x5a, Y.bytes);
            mtl::Dispatch d;
            d.p = &p;
            d.grid[0] = (uint32_t)((N + 23) / 24);
            d.tg[0] = 256;
            d.args = {mtl::Arg::B(W), mtl::Arg::B(S), mtl::Arg::B(X), mtl::Arg::B(Y), mtl::Arg::V(N), mtl::Arg::V(K), mtl::Arg::V(N)};
            cx.run_graph({d});
            const size_t used = (size_t)M * N * 4;
            bool ok = std::memcmp(Y.ptr, ref.ptr, used) == 0;
            for (size_t i = used; i < Y.bytes; ++i) ok = ok && Y.as<uint8_t>()[i] == 0x5a;
            ++checked;
            if (!ok) { std::printf("FAIL N=%d K=%d M=%d differs from the one-row kernel\n", N, K, M); ++bad; }
        }
        for (mtl::Buffer* b : {&W, &S, &X, &ref, &Y}) cx.free(*b);
    }
    std::printf("ink_i8_mb_test: %d cases, %d failed\n", checked, bad);
    return bad ? 1 : 0;
}
