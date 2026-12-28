# addr24.py RAW: one op per layer run on a library built with -DHTP_PROBE_ADDR=ON: every layer's time inside the NPU
# (median over full-clock passes) next to where its weights are mapped on the NPU side.
import re, statistics as st, sys

ops, passes, addr = [], [], []
for l in open(sys.argv[1], errors='replace'):
    m = re.search(r'profile-op .*usec (\d+) cycles \d+ start \d+ mhz ([0-9.]+).*pmu \[([0-9,]+)\]', l)
    if m:
        p = [int(v) for v in m.group(3).split(',')]
        if p[7] == 0xADD0:
            addr.append(p)
        ops.append((int(m.group(1)), float(m.group(2))))
    elif l.startswith('STEP'):
        passes.append(ops)
        ops = []
n = len(passes[-1])
passes = [p for p in passes[3:] if len(p) == n and all(o[1] >= 1990 for o in p)]  # the probed passes are left out
assert passes and len(addr) >= n, 'no full-clock pass or no probe values'
med = [st.median(p[i][0] for p in passes) / 1000 for i in range(n)]
print(f"{sys.argv[1]}: {len(passes)} full-clock passes, total {sum(med):.2f} ms, per layer {sum(med) / n:.3f} ms")
print("layer     ms  address   phys.page  breaks  pages  (address ^ physical) lowest bit")
for i, a in enumerate(addr[:n]):
    x = a[0] ^ ((a[1] << 12) & 0xFFFFFFFF)
    print(f"{i:5d} {med[i]:6.2f}  {a[0]:08x}  {a[1]:08x}  {a[2]:6d} {a[6]:6d}  {(x & -x) >> 20} MB")
