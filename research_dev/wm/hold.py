# hold.py RAW BURST: one long run with idle between bursts of BURST passes (weights held): per burst, the median
# time inside the NPU of a pass (sum of its ops, full-clock passes, first two passes of the burst left out)
import sys, re, statistics as st
B = int(sys.argv[2]); ops = []; passes = []
for l in open(sys.argv[1], errors='replace'):
    m = re.search(r'profile-op .*usec (\d+) cycles \d+ start \d+ mhz ([0-9.]+)', l)
    if m: ops.append((int(m.group(1)), float(m.group(2))))
    elif l.startswith('STEP'):
        passes.append((float(l.split()[4]), ops)); ops = []
n = len(passes[-1][1]); t0 = passes[0][0]; out = []
ddr = []  # optional third argument: ddrs.sh log (phone clock in s, DDR kHz, LLCC kHz)
if len(sys.argv) > 3:
    for l in open(sys.argv[3], errors='replace'):
        w = l.split()
        if len(w) == 3 and w[1].isdigit(): ddr.append((float(w[0]) * 1000, int(w[1]) // 1000, int(w[2]) // 1000))
for b in range(0, len(passes), B):
    g = [p for p in passes[b + 2:b + B] if len(p[1]) == n and all(o[1] >= 1990 for o in p[1])]
    if g:
        lay = [st.median(p[1][i][0] for p in g) / 1000 for i in range(n)]
        a0, a1 = passes[b][0], passes[min(b + B, len(passes)) - 1][0] + 60
        d = [x for x in ddr if a0 <= x[0] <= a1]; r = [x for x in ddr if a0 - 5000 <= x[0] < a0 - 500]
        ds = ('DDR MHz in the burst ' + ' '.join(str(x[1]) for x in d[:24]) + ' | idle before: ' + str(sorted(set(x[1] for x in r)))) if ddr else ''
        out.append(((passes[b][0] - t0) / 1000, st.median(sum(o[0] for o in p[1]) for p in g) / 1000, len(g), sum(v <= 2.30 for v in lay), max(lay), ds))
print(f"{sys.argv[1]}: {len(passes)} passes, {len(out)} bursts with full-clock passes")
print('  at s : ms per pass (full-clock passes; layers at 2.30 ms or less; slowest layer)')
for t, ms, k, f, mx, ds in out: print(f"  {t:6.0f} : {ms:6.2f}  ({k}; {f}; {mx:.2f}) {ds}")
v = [o[1] for o in out]; print(f"  first {v[0]:.2f}  last {v[-1]:.2f}  min {min(v):.2f}  max {max(v):.2f}  median {st.median(v):.2f} ms")
