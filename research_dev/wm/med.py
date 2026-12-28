# med.py RAW [-v]: replay run -> per step (index + name) median host time and median time inside the NPU (profile-op
# usec printed just before the STEP line), over the COLD passes only: passes 2.. in which every op ran at the full
# clock (>= 1990 MHz). Also: how many passes were cold and when the first clock cut came. A step with several ops
# (WM_ONE: the whole layer is one step) counts the sum of their times and the lowest clock among them.
import sys, statistics as st, collections, re
P = collections.OrderedDict(); last = None; t0 = None
for l in open(sys.argv[1], errors='replace'):
    f = l.split()
    m = re.search(r'usec (\d+) cycles .* mhz ([0-9.]+)', l)
    if m and 'profile-op' in l:
        u, z = int(m.group(1)) / 1000.0, float(m.group(2))
        last = (u, z) if last is None else (last[0] + u, min(last[1], z))
    if f[:1] == ['STEP']:
        t0 = float(f[4]) if t0 is None else t0
        P.setdefault(int(f[1]), []).append((int(f[2]), f[3], float(f[5]), last, float(f[4]) - t0)); last = None
ns = max(len(v) for v in P.values())
full = {p: v for p, v in P.items() if p >= 2 and len(v) == ns and all(s[3] for s in v)}
cold = {p: v for p, v in full.items() if all(s[3][1] >= 1990 or s[3][1] == 0 for s in v)}  # 0 MHz = an op the NPU refused
cut = [p for p in sorted(full) if p not in cold]
def tab(sel):
    h = [st.median(v[i][2] for v in sel.values()) for i in range(ns)]; o = [st.median(v[i][3][0] for v in sel.values()) for i in range(ns)]
    return h, o
if not cold: print(f"no cold pass of {len(full)}"); sys.exit(1)
h, o = tab(cold)
bad = [i for i in range(ns) if h[i] < o[i] or o[i] == 0]  # an op the NPU refused returns at once (0 usec, or the previous op's time)
if bad: print('REFUSED steps (host time below NPU time):', bad)
if '-v' in sys.argv:
    v0 = next(iter(cold.values()))
    for i in range(ns): print(f"{v0[i][0]:2d} {v0[i][1]:34s} host {h[i]:7.3f} ms  inside the NPU {o[i]:7.3f} ms")
c = f"first clock cut at pass {cut[0]} = {full[cut[0]][0][4] / 1000:.2f} s after the start (lowest clock {min(s[3][1] for p in cut for s in full[p]):.0f} MHz)" if cut else "no clock cut"
print(f"layer cold: inside the NPU {sum(o):.3f} ms, host {sum(h):.3f} ms, {ns} steps, {len(cold)} cold passes of {len(full)}; {c}")
if cut and len(cut) >= 10:
    h2, o2 = tab({p: full[p] for p in cut[-10:]}); print(f"last 10 passes (clock cut): inside the NPU {sum(o2):.3f} ms")
