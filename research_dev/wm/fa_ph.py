# fa_ph.py RAW: per attention step of a replay log, the median time and the phase timers of the lookahead kernel
# (fa-look.h, profile slots in 16-cycle units) in microseconds, over the cold passes (passes 2.., every op >= 1990 MHz).
# Columns: total | q load | key fetch + first products | fetch waits | waits for the matrix unit | softmax (dispatch,
# vector threads, running max / sum, rescale tiles) | finish (normalise, store) | matrix unit busy (overlaps the others).
# Pipelined variants (37 and up): "q load" = time inside the transfer calls, "keys" = pushes to the matrix-unit queue.
import sys, re, statistics as st, collections
P = collections.OrderedDict(); last = None
for l in open(sys.argv[1], errors='replace'):
    m = re.search(r'usec (\d+) cycles \d+ start \d+ mhz ([0-9.]+) pmu \[([0-9,]+)\]', l)
    if m and 'profile-op FLASH_ATTN' in l:
        last = (int(m.group(1)), float(m.group(2)), [int(x) for x in m.group(3).split(',')])
    f = l.split()
    if f[:1] == ['STEP'] and last:
        P.setdefault((int(f[2]), f[3]), []).append((int(f[1]),) + last); last = None
if not P: sys.exit('no attention step')
cold = set.intersection(*[{r[0] for r in v if r[0] >= 2 and r[2] >= 1990} for v in P.values()])
print(f"{len(cold)} cold passes; microseconds")
print(f"{'step':40s} {'total':>7s} {'q load':>7s} {'keys':>6s} {'fetch':>6s} {'mx wait':>7s} {'softmax':>7s} {'finish':>7s} | {'mx busy':>7s}")
for (i, name), v in P.items():
    r = [x for x in v if x[0] in cold]
    us = lambda s: st.median(x[3][s] * 16 / x[2] for x in r)
    print(f"{i:2d} {name:37s} {st.median(x[1] for x in r):7.0f} {us(0):7.0f} {us(2):6.0f} {us(3):6.0f} {us(4):7.0f} {us(5):7.0f} {us(6):7.0f} | {us(1):7.0f}")
