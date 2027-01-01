"""Two-level table for the mantissa of 2^(f / 2048), f = 0 .. 2047: 16 segments (top 4 bits of f), value A and slope B per segment,
g = A + ((B * r * 2 + 0x8000) >> 16) with r = the low 7 bits (the vector unit's rounding fractional multiply). Picks integer A, B per segment
that minimise the largest error against 1024 * (2^(f / 2048) - 1), prints the two tables in the layout of vlut16 (128-byte mode, entry w at halfword 2 w)."""
import math
mpy = lambda b, r: (b * r * 2 + 0x8000) >> 16
g = lambda f: 1024 * (2 ** (f / 2048) - 1)
A, B, worst = [], [], 0
for s in range(16):
    t = [g(128 * s + r) for r in range(128)]; a0 = round(t[0]); b0 = round((t[127] - t[0]) / 127 * 32768); best = None
    for a in range(a0 - 2, a0 + 3):
        for b in range(b0 - 400, b0 + 401, 4):
            e = max(abs(a + mpy(b, r) - t[r]) for r in range(128))
            if best is None or e < best[0]: best = (e, a, b)
    A.append(best[1]); B.append(best[2]); worst = max(worst, best[0])
assert all(0 <= a < 1024 for a in A) and all(0 < b < 32768 for b in B) and worst < 1.0, worst
lay = lambda T: ", ".join(str(T[i // 2]) if i % 2 == 0 and i < 32 else "0" for i in range(64))
print(f"// largest error {worst:.3f} mantissa steps (fa_exp2_int: 0.62)")
print(f"static const uint16_t fa_lut_a[64] __attribute__((aligned(128))) = {{ {lay(A)} }};")
print(f"static const uint16_t fa_lut_b[64] __attribute__((aligned(128))) = {{ {lay(B)} }};")
