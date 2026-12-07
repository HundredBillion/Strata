// Tests for the INT8 trunk + LM-head switch on Apple GPUs (ink_i8_trunk_rule.h).
#include "metal/ink_i8_trunk_rule.h"

#include <cstdio>
#include <initializer_list>

int main() {
    int bad = 0;
    auto chk = [&](bool c, const char* what) { if (!c) { std::fprintf(stderr, "FAIL: %s\n", what); ++bad; } };
    using ink_metal::I8TrunkInputs;
    using ink_metal::i8_trunk_decide;
    using ink_metal::i8_trunk_min_m;

    I8TrunkInputs base;  // nothing requested, Apple10 GPU, M5 Max path off
    base.apple10 = true;

    // 1. Default stays off.
    chk(!i8_trunk_decide(base).on, "default is off");

    // 2. The standalone flag turns it on for an Apple10 GPU (the M5 Pro).
    { auto in = base; in.flag = "1"; chk(i8_trunk_decide(in).on, "STRATA_INK_I8_TRUNK=1 on Apple10 is on"); }

    // 3. Refused on an older GPU, and says why.
    { auto in = base; in.flag = "1"; in.apple10 = false;
      auto d = i8_trunk_decide(in);
      chk(!d.on, "refused without Apple10");
      chk(d.why != nullptr && d.why[0] != '\0', "refusal gives a reason"); }

    // 4. Only the exact value "1" counts, like the other STRATA_INK_* switches.
    for (const char* v : {"0", "", "true", "yes", "11", " 1"}) {
        auto in = base; in.flag = v;
        chk(!i8_trunk_decide(in).on, "malformed flag value is off");
    }

    // 5. The M5 Max FAST mode keeps its INT8 trunk by default (unchanged behavior).
    { auto in = base; in.m5_fast_active = true; chk(i8_trunk_decide(in).on, "M5 Max FAST keeps INT8 trunk"); }

    // 6. ...and its existing opt-out still works.
    { auto in = base; in.m5_fast_active = true; in.m5_opt_out = true;
      chk(!i8_trunk_decide(in).on, "STRATA_INK_M5MAX_I8_TRUNK=0 still opts out"); }

    // 7. The M5 Max EXACT mode promises bit-identical greedy output, so a lossy
    //    INT8 trunk must never turn on there, even when the new flag asks for it.
    { auto in = base; in.m5_exact_active = true; in.flag = "1";
      auto d = i8_trunk_decide(in);
      chk(!d.on, "EXACT mode wins over the flag");
      chk(d.why != nullptr && d.why[0] != '\0', "EXACT refusal gives a reason"); }

    // 8. With the verify fix on, windows of 2..8 rows must use the one-row kernel, like decode.
    chk(i8_trunk_min_m(true, nullptr) == 9, "verify_m1_match forces min M 9");
    chk(i8_trunk_min_m(true, "5") == 9, "verify_m1_match beats the env override");

    // 9. Otherwise the measured crossover (5) or a valid override.
    chk(i8_trunk_min_m(false, nullptr) == 5, "default crossover 5");
    chk(i8_trunk_min_m(false, "7") == 7, "env override");
    chk(i8_trunk_min_m(false, "0") == 5 && i8_trunk_min_m(false, "abc") == 5, "bad override ignored");

    // Repeat call gives the same answer (no hidden state).
    { auto in = base; in.flag = "1"; chk(i8_trunk_decide(in).on == i8_trunk_decide(in).on, "decision is repeatable"); }

    if (bad) return 1;
    std::printf("ink_i8_trunk_rule_test: ok\n");
    return 0;
}
