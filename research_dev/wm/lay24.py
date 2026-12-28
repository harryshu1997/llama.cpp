# lay24.py RAW [OPS_PER_LAYER]: per-layer time inside the NPU (sum of the layer's ops, median over full-clock passes 2..)
import sys, re, statistics as st
n_op = int(sys.argv[2]) if len(sys.argv) > 2 else 4
ops = []; passes = []
for l in open(sys.argv[1], errors='replace'):
    m = re.search(r'profile-op .*usec (\d+) cycles \d+ start \d+ mhz ([0-9.]+)', l)
    if m: ops.append((int(m.group(1)), float(m.group(2))))
    elif l.startswith('STEP'):
        passes.append(ops); ops = []
passes = [p for p in passes[2:] if len(p) == len(passes[-1]) and all(o[1] >= 1990 for o in p)]
assert passes, 'no full-clock pass'
n = len(passes[0]); assert n % n_op == 0
med = [st.median(p[i][0] for p in passes) for i in range(n)]
lay = [sum(med[i:i + n_op]) / 1000 for i in range(0, n, n_op)]
print(f"{sys.argv[1]}: {len(passes)} full-clock passes, {len(lay)} layers, total {sum(lay):.2f} ms, per layer mean {sum(lay)/len(lay):.3f} min {min(lay):.3f} max {max(lay):.3f}; layers within 5 % of the fastest: {sum(1 for v in lay if v <= 1.05 * min(lay))}")
print('  per layer ms:', ' '.join(f'{v:.2f}' for v in lay))
