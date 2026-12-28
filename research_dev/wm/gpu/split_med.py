# split_med.py RAW...: medians of split.cpp's TRIAL lines over the COLD rounds only: rounds in which every NPU op
# (the backend's profile-op lines printed before the TRIAL line) ran at the full clock (>= 1990 MHz).
import sys, re, statistics as st
for f in sys.argv[1:]:
    rounds, mhz, head = [], [], ''
    for l in open(f, errors='replace'):
        m = re.search(r'profile-op .* mhz ([0-9.]+)', l)
        if m: mhz.append(float(m.group(1)))
        if l.startswith('SPLIT shape'): head = l.strip()[6:]
        if l.startswith('TRIAL'):
            v = [float(x) for x in l.split()[2:]]; rounds.append((v, min(mhz) if mhz else 0)); mhz = []
    cold = [v for v, c in rounds[1:] if c >= 1990]
    if not cold: print(f, 'no cold round of', len(rounds)); continue
    a, b, c, dn, da = (st.median(x[i] for x in cold) for i in range(5))
    print(f"{head}\n  {len(cold)} cold rounds of {len(rounds)}: NPU all rows {a:.2f} ms | NPU its rows alone {b:.2f} | GPU its rows alone {c:.2f} | both: NPU part {dn:.2f} "
          f"(+{100 * (dn / b - 1) if b else 0:.1f} %), total {da:.2f} ms = {100 * (da / a - 1):+.1f} % against the NPU alone")
