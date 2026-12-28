# silu_table.py: SiLU for the decoder convolutions (htp/wm-conv.h): 16 segments of a quadratic, in fp16 steps.
#   act(x) = max(x, 0) + e(u), u = min(|x|, 15 h), e(u) = -u / (1 + exp(u)); i = round(u / h), d = u - i h in [-h/2, h/2],
#   e = a[i] + d (b[i] + d c[i]). i = low bits of u + M, M chosen so that fp16's step at M is h. a[0] = 0: act(x) = x / 2 near 0.
# The decoder's inputs have an rms of 0.9 and a largest value of 13.7 (real latents). "emit" prints the C tables (d there in units of h).
import numpy as np, sys
f = np.float16; E = lambda u: -u / (1 + np.exp(u)); S = lambda x: x / (1 + np.exp(-x))
def fit(h):
    T = []
    for i in range(16):
        d = np.cos(np.pi * (np.arange(400) + .5) / 400) * h / 2
        if i == 0: b, c = np.linalg.lstsq(np.stack([d, d * d], 1), E(d), rcond=None)[0]; T.append((0, b, c))  # E continues smoothly below 0
        else: c, b, a = np.polyfit(d, E(i * h + d), 2); T.append((a, b, c))
    return np.array(T).astype(f)
def ev(T, h, x):
    M = f(1536 * h); u = np.minimum(np.abs(x), f(15 * h)); m = (u + M).astype(f); i = m.view(np.uint16) & 255
    d = (u - (m - M).astype(f)).astype(f); a, b, c = T[i, 0], T[i, 1], T[i, 2]
    e = ((((d * c).astype(f) + b).astype(f) * d).astype(f) + a).astype(f)
    return (np.maximum(x, f(0)) + e).astype(f)
if __name__ == '__main__':
    H = (0.5, 1.0)
    if sys.argv[1:] == ['emit']:
        T = fit(0.5) * f([1, .5, .25])  # for d in steps of h; one 32-bit word per segment, its low half: a, b, c
        for l in range(3):
            w = [v for t in T for v in (t[l], f(0))]
            print('    { ' + ', '.join('0x%04x' % v for v in np.array(w, f).view(np.uint16)) + ' },')
        sys.exit()
    rng = np.random.default_rng(1); x = rng.normal(0, .88, 1000000).astype(f); g = np.arange(65536, dtype=np.uint16).view(f); g = g[np.abs(g) <= 16]
    for h in H:
        T = fit(h)
        for n, z in (('random, rms 0.88', x), ('every fp16 value in +-16', g)):
            r = S(z.astype(np.float64)); y = ev(T, h, z).astype(np.float64); fl = r.astype(f).astype(np.float64)
            print(f"h {h}: {n}: error {((y-r)**2).sum()/(r**2).sum():.3g} of the signal (rounding alone {((fl-r)**2).sum()/(r**2).sum():.3g}), largest {np.abs(y-r).max():.3g} at {z[np.abs(y-r).argmax()]}")
    x64 = x.astype(np.float64); r = S(x64)
    assert ((ev(fit(.5), .5, x) - r)**2).sum() / (r**2).sum() < 1.2e-7
