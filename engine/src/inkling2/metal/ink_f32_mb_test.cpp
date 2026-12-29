// The F32 verify kernels (STRATA_INK_F32_MB=1) against ink_linear_f32 run one row at a time, byte for byte, on random
// weights. Needs a GPU, not a model.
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
    const int lib = cx.compile_try({}, std::string(ink_metal::kInkMetalIqGridsSrc) + "\n" + ink_metal::kInkMetalCodecsSrc, false, &why);
    if (lib < 0) {
        std::printf("ink_f32_mb_test: the shader library does not compile: %s\n", why.c_str());
        return 1;
    }
    const mtl::Pipeline mv = cx.pipeline(lib, "ink_linear_f32");
    std::mt19937 rng(20261222);
    // Magnitudes from 2^-12 to 2^11, so a different order of adding would show in the low bits.
    auto rnd = [&] {
        const float m = std::ldexp(1.0f + (rng() % (1u << 23)) / float(1u << 23), (int)(rng() % 24) - 12);
        return (rng() & 1u) ? m : -m;
    };
    int bad = 0, checked = 0;
    // The engine's matrices (controllers, router), then row counts that leave a partial group of 4 and short or uneven K.
    const int shapes[][2] = {{64, 4608}, {128, 2304}, {1, 2304}, {3, 512}, {66, 2300}, {9, 132}, {5, 4}};
    for (const auto& s : shapes) {
        const int N = s[0], K = s[1];
        const size_t guard = 64;
        mtl::Buffer W = cx.alloc((size_t)N * K * 4), X = cx.alloc(8ul * K * 4);
        mtl::Buffer ref = cx.alloc(8ul * N * 4), Y = cx.alloc((8ul * N + guard) * 4);
        for (size_t i = 0; i < (size_t)N * K; ++i) W.as<float>()[i] = rnd();
        for (int i = 0; i < 8 * K; ++i) X.as<float>()[i] = rnd();
        std::vector<mtl::Dispatch> one(8);
        for (int m = 0; m < 8; ++m) {
            one[m].p = &mv;
            one[m].grid[0] = (uint32_t)((N + 3) / 4);
            one[m].tg[0] = 128;
            one[m].args = {mtl::Arg::B(W), mtl::Arg::B(X, (size_t)m * K * 4), mtl::Arg::B(ref, (size_t)m * N * 4),
                           mtl::Arg::V(N), mtl::Arg::V(K), mtl::Arg::V(1)};
        }
        cx.run_graph(one);
        for (int M = 2; M <= 8; ++M) {
            const mtl::Pipeline p = cx.pipeline(lib, "ink_linear_f32_mb" + std::to_string(M));
            std::memset(Y.ptr, 0x5a, Y.bytes);
            mtl::Dispatch d;
            d.p = &p;
            d.grid[0] = (uint32_t)((N + 3) / 4);
            d.tg[0] = 128;
            d.args = {mtl::Arg::B(W), mtl::Arg::B(X), mtl::Arg::B(Y), mtl::Arg::V(N), mtl::Arg::V(K), mtl::Arg::V(M)};
            cx.run_graph({d});
            const size_t used = (size_t)M * N * 4;
            bool ok = std::memcmp(Y.ptr, ref.ptr, used) == 0;
            for (size_t i = used; i < Y.bytes; ++i) ok = ok && Y.as<uint8_t>()[i] == 0x5a;
            ++checked;
            if (!ok) { std::printf("FAIL N=%d K=%d M=%d differs from the one-row kernel\n", N, K, M); ++bad; }
        }
        for (mtl::Buffer* b : {&W, &X, &ref, &Y}) cx.free(*b);
    }
    std::printf("ink_f32_mb_test: %d cases, %d failed\n", checked, bad);
    return bad ? 1 : 0;
}
