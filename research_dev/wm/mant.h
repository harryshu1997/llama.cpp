// mant.h: fp16 value with only its top m mantissa bits kept (round to nearest, ties up; sign kept; stays finite).
// m = 10 leaves the value as it is, m = 0 gives a power of two. Used by wm_layer.cpp (WM_WMANT, WM_XMANT) and mant_test.cpp.
#include <cstdint>
static inline uint16_t mant_round(uint16_t u, int m) {
    const uint32_t low = (1u << (10 - m)) - 1;                    // the mantissa bits that become 0
    uint32_t       mag = ((u & 0x7fffu) + ((low + 1) >> 1)) & ~low;  // may carry into the exponent: the next power of two
    if (mag >= 0x7c00u) {
        mag = 0x7c00u - (low + 1);
    }
    return (uint16_t) ((u & 0x8000u) | mag);
}
