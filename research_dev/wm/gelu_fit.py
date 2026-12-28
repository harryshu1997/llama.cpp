# gelu_fit.py: cheap fp16 activations for the NPU's vector unit. act(x) = max(x, 0) + e(|x|), e(u) = act(u) - u for u >= 0
# (GELU, ggml's tanh form: e in [-0.17, 0], ~0 beyond u = 4; SiLU: e = -u / (1 + exp(u)), ~0 beyond u = 16).
# e is fitted on [0, U] by a polynomial in t = u * 2/U - 1 and evaluated with fp16 Horner steps (numpy float16 = IEEE
# round to nearest, as the vector unit's fp16 multiply and add). Prints the error against the exact function and,
# with "emit", the C tables used by wm-linear.h.
import numpy as np, sys
def gelu(x): return 0.5 * x * (1 + np.tanh(0.79788456080286535588 * x * (1 + 0.044715 * x * x)))
def silu(x): return x / (1 + np.exp(-x))
rng = np.random.default_rng(1)
def fit(act, deg, U):
    tt = np.cos(np.pi * (np.arange(4000) + 0.5) / 4000)
    uu = (tt + 1) * U / 2
    return np.polynomial.chebyshev.cheb2poly(np.polynomial.chebyshev.chebfit(tt, act(uu) - uu, deg))
def ev(mono, U, xs):
    c16 = mono.astype(np.float16); deg = len(mono) - 1
    u = np.minimum(np.abs(xs), np.float16(U))
    t = ((u * np.float16(2 / U)).astype(np.float16) - np.float16(1)).astype(np.float16)
    acc = np.full(t.shape, c16[deg], np.float16)
    for k in range(deg - 1, -1, -1):
        acc = (acc * t).astype(np.float16); acc = (acc + c16[k]).astype(np.float16)
    return (np.maximum(xs, np.float16(0)) + acc).astype(np.float16)
def report(name, act, deg, U, rms, lim):
    xs = np.concatenate([rng.normal(0, rms, 400000), np.linspace(-lim, lim, 400001)]).astype(np.float16)
    x64 = xs.astype(np.float64); ref = act(x64); n = 400000
    mono = fit(act, deg, U); d = ev(mono, U, xs).astype(np.float64) - ref
    fl = ref.astype(np.float16).astype(np.float64) - ref
    print(f"{name} deg {deg:2d} U {U:4.1f} input rms {rms}: error {np.sum(d[:n]**2)/np.sum(ref[:n]**2):.3g} of the signal (floor {np.sum(fl[:n]**2)/np.sum(ref[:n]**2):.3g}), "
          f"largest difference random {np.abs(d[:n]).max():.3g}, grid +-{lim} {np.abs(d).max():.3g} (floor {np.abs(fl).max():.3g}), largest on x<0 {np.abs(d[xs<0]).max():.3g}")
    return mono
if len(sys.argv) > 1 and sys.argv[1] == 'emit':
    for name, act, deg, U in (('gelu', gelu, 8, 4.0), ('silu', silu, int(sys.argv[2]), float(sys.argv[3]))):
        m = fit(act, deg, U).astype(np.float16)
        print(f"// {name}: U {U}, degree {deg}; fp16 bit patterns of the coefficients of t^0 .. t^{deg}")
        print("{ " + ", ".join(f"0x{int(v.view(np.uint16)):04x}" for v in m) + " },")
    sys.exit(0)
for deg in (8, 10): report('gelu', gelu, deg, 4.0, 0.814, 6)
for rms in (1.0, 3.0):
    for U in (12.0, 16.0):
        for deg in (10, 12, 14, 16):
            report('silu', silu, deg, U, rms, 20)
