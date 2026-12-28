# npuops.py FILE LAYERS: per-op medians of vklayer's NPU ops (profile lines): NPU alone, shared; full-clock passes only
import re, sys, statistics as st
L = int(sys.argv[2]); A, B = 8, 11
ops = []
for l in open(sys.argv[1], errors='replace'):
    m = re.search(r'profile-op (\S+?)[|:].*?usec (\d+) cycles \d+ start (\d+) mhz ([0-9.]+)', l)
    if m: ops.append((m.group(1), int(m.group(2)), float(m.group(4)), int(m.group(3)), l))
na, nb = A * L, B * L - 1
i = 0; pa = []; pb = []
passes = [('a', na), ('b', nb)]                   # first uses, then rounds a, b (VKL_CHECK=0)
while i < len(ops):
    for k, n in passes:
        if i + n <= len(ops): (pa if k == 'a' else pb).append(ops[i:i + n])
        i += n
names_a = 'attn o xq xattn xo up down qkv'.split(); names_b = 'wait attn_gpu signal attn o xq xattn xo up down qkv'.split()
for nm, P, names in (('NPU alone', pa[1:], names_a), ('shared', pb[1:], names_b)):
    v = {n: [] for n in names}; clk = []
    for p in P:
        q = p if nm == 'NPU alone' else [None] + p
        for j, o in enumerate(q):
            if o: v[names[j % len(names)]].append(o[1]); clk.append(o[2])
    med = {n: st.median(x) for n, x in v.items()}
    print(f"{nm}: {len(P)} passes, lowest clock {min(clk):.0f} MHz:", ' '.join(f"{n} {med[n]:.0f}" for n in names), f"| sum {sum(med.values()):.0f} us")
