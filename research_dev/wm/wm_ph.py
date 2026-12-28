# wm_ph.py RAW: per MUL_MAT step of a replay log, the median time and the phase timers of the tile-order linear kernels
# (wm-linear.h, profile slots in 16-cycle units), in microseconds over the cold passes (passes 2.., every op >= 1990 MHz).
# Columns: total | input conversion | waits for transfers (weights) | waits for the matrix unit | output store |
# activation pass | rest of the main thread | not timed (a whole-layer op: its attention) || matrix unit busy | MB
# through the transfer engine and the rate MB / total.
import sys, re, statistics as st, collections
P = collections.OrderedDict(); last = None; allp = collections.defaultdict(list)
for l in open(sys.argv[1], errors='replace'):
    m = re.search(r'usec (\d+) cycles \d+ start \d+ mhz ([0-9.]+) pmu \[([0-9,]+)\]', l)
    if m and 'profile-op' in l:
        last = (int(m.group(1)), float(m.group(2)), [int(x) for x in m.group(3).split(',')], 'MUL_MAT' in l)
    f = l.split()
    if f[:1] == ['STEP'] and last:
        allp[int(f[1])].append(last[1])
        if last[3]: P.setdefault((int(f[2]), f[3]), []).append((int(f[1]),) + last[:3])
        last = None
if not P: sys.exit('no MUL_MAT step')
cold = {p for p, z in allp.items() if p >= 2 and min(z) >= 1990}
print(f"{len(cold)} cold passes; microseconds")
print(f"{'step':44s} {'total':>6s} {'conv':>5s} {'w wait':>6s} {'mx wait':>7s} {'store':>5s} {'act':>5s} {'rest':>5s} {'untimed':>7s} || {'mx busy':>7s} {'MB':>6s} {'GB/s':>5s}")
tot = [0.0] * 11
for (i, name), v in P.items():
    r = [x for x in v if x[0] in cold]
    if not r: continue
    us = lambda s: st.median(x[3][s] * 16 / x[2] for x in r)
    t = st.median(x[1] for x in r); mb = st.median(x[3][7] for x in r) / 1024
    row = [t, us(0), us(2), us(3), us(4), us(6), us(5), 0, us(1), mb]
    row[7] = t - sum(row[1:7])
    for j, x in enumerate(row): tot[j] += x
    print(f"{i:2d} {name[:41]:41s} {row[0]:6.0f} {row[1]:5.0f} {row[2]:6.0f} {row[3]:7.0f} {row[4]:5.0f} {row[5]:5.0f} {row[6]:5.0f} {row[7]:7.0f} || {row[8]:7.0f} {mb:6.1f} {mb / t * 1000:5.1f}")
if len(P) > 1:
    print(f"{'   sum':44s} {tot[0]:6.0f} {tot[1]:5.0f} {tot[2]:6.0f} {tot[3]:7.0f} {tot[4]:5.0f} {tot[5]:5.0f} {tot[6]:5.0f} {tot[7]:7.0f} || {tot[8]:7.0f} {tot[9]:6.1f} {tot[9] / tot[0] * 1000:5.1f}")
