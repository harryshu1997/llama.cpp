# lay24med.py RAW...: per-layer median over several runs (each run: median over its full-clock passes), one op per layer
import sys, re, statistics as st
runs = []
for f in sys.argv[1:]:
    ops, passes = [], []
    for l in open(f, errors='replace'):
        m = re.search(r'profile-op .*usec (\d+) cycles \d+ start \d+ mhz ([0-9.]+)', l)
        if m: ops.append((int(m.group(1)), float(m.group(2))))
        elif l.startswith('STEP'): passes.append(ops); ops = []
    n = len(passes[-1]); passes = [p for p in passes[2:] if len(p) == n and all(o[1] >= 1990 for o in p)]
    assert passes, f + ': no full-clock pass'
    runs.append([st.median(p[i][0] for p in passes) / 1000 for i in range(n)])
tot = sorted(sum(r) for r in runs); lay = [st.median(r[i] for r in runs) for i in range(len(runs[0]))]
print(f"{len(runs)} runs, totals {' '.join('%.2f' % t for t in tot)} ms, median {st.median(tot):.2f} ms = {100 * st.median(tot) / 52.8 - 100:+.1f} % against 52.8 ms")
print(f"layers at 2.30 ms or less: {sum(v <= 2.30 for v in lay)}, at 2.50 ms or less: {sum(v <= 2.50 for v in lay)} of {len(lay)}")
print('per layer ms:', ' '.join('%.2f' % v for v in lay))
