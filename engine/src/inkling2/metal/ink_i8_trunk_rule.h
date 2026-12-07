// engine/src/inkling2/metal/ink_i8_trunk_rule.h - when the INT8 trunk + LM head runs on Apple GPUs.
//
// About half of the bytes Inkling-2-Mini reads per decoded token are BF16 trunk weights
// (attention, read 3x by the looped core layers) and the BF16 LM head. Storing them as
// INT8 roughly halves that traffic. The kernels already exist for the M5 Max FAST mode;
// this rule also lets any Apple10 GPU (the M5 Pro) opt in with STRATA_INK_I8_TRUNK=1,
// without turning on the rest of that mode. It is lossy, so it stays off by default.
// Kept free of Metal headers so it can be unit tested on its own.
#pragma once

#include <cstdlib>

namespace ink_metal {

struct I8TrunkInputs {
    const char* flag = nullptr;   // value of STRATA_INK_I8_TRUNK (nullptr when unset)
    bool apple10 = false;         // GPU family Apple10 (M5 generation) - the INT8 matrix kernels need it
    bool m5_fast_active = false;  // M5 Max FAST mode is on (it enables INT8 trunk by itself)
    bool m5_exact_active = false; // M5 Max EXACT mode is on (promises bit-identical greedy output)
    bool m5_opt_out = false;      // STRATA_INK_M5MAX_I8_TRUNK=0 was set
};

struct I8TrunkDecision {
    bool on = false;
    const char* why = "";         // short reason, printed when a request is refused
};

inline bool i8_flag_is_on(const char* v) { return v && v[0] == '1' && v[1] == '\0'; }

inline I8TrunkDecision i8_trunk_decide(const I8TrunkInputs& in) {
    // EXACT promises bit-identical greedy output; a lossy INT8 trunk would break that promise.
    if (in.m5_exact_active) return {false, "the M5 Max EXACT mode is lossless only"};
    // An explicit request for this one feature wins over the M5 Max bundle's opt-out.
    if (i8_flag_is_on(in.flag)) {
        if (!in.apple10) return {false, "needs an Apple10 (M5-generation) GPU"};
        return {true, "STRATA_INK_I8_TRUNK=1"};
    }
    if (in.m5_fast_active && !in.m5_opt_out) return {true, "M5 Max FAST mode"};
    return {false, "not requested"};
}

// Smallest batch (rows) that uses the INT8 matrix-matrix kernel instead of the
// one-row matrix-vector kernel. Measured crossover on Apple10 is 5 rows. With the
// verify fix (STRATA_INK_M_INVARIANT=1) a verify window of 2..8 rows must run the
// same kernel as a single decoded token, otherwise its sums are added in a different
// order and a "verified" token can differ from plain decoding, so it becomes 9.
inline int i8_trunk_min_m(bool verify_m1_match, const char* env_override) {
    if (verify_m1_match) return 9;
    if (env_override) {
        const int v = std::atoi(env_override);
        if (v > 0) return v;
    }
    return 5;
}

}  // namespace ink_metal
