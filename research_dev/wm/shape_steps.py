# shape_steps.py OUTDIR: step files for the row-count curves of the Matrix-Game ops on the NPU (README: shape curves).
# One file per op and block-size family; every step is the op at another row count, with block sizes chosen for it.
# Families: "tuned" keeps the sizes tuned for 2,640 rows; "bal" splits the rows into equal row blocks (as few as
# fit); the others change the column chunk. Sizes that do not fit the fast memory are refused by the NPU (med.py
# lists them) and simply drop out of the curve. "split" holds the feed-forward pair with fewer rows or hidden units.
import os, sys
import gen_steps as g
pad = lambda x, q=32: (x + q - 1) // q * q
ROWS = sorted(set(list(range(96, 2641, 96)) + [2640, 32, 64, 640, 656, 672, 688, 704, 1312, 1328, 1344, 1360, 1376, 1984, 2016]))
HID = [8960, 8448, 7936, 7424, 7168, 6912, 6400, 5888, 4608]   # hidden units left on the NPU (multiples of 256: 8 slabs of whole tiles)
def blocks(m, cap):  # equal row blocks, as few as fit under cap rows
    n = -(-m // cap)
    return pad(-(-m // n))
def fam(op):
    if op == 'up':    # 1536 -> 8960, f32 + norm in, GELU, tile-order out
        mk = lambda m, mc, nc: g.lin(1536, 8960, m, 277, mc, nc, f"up_m{m}_mc{mc}_nc{nc}", act=2)
        return {'tuned': [mk(m, 1344, 128) for m in ROWS], 'bal128': [mk(m, blocks(m, 1344), 128) for m in ROWS],
                'bal256': [mk(m, blocks(m, 1184), 256) for m in ROWS], 'bal64': [mk(m, blocks(m, 1344), 64) for m in ROWS],
                'one64': [mk(m, pad(m), 64) for m in ROWS if 1344 < m <= 2240]}
    if op == 'down':  # 8960 -> 1536 in 8 slabs, tile-order in, f32 + residual out
        mk = lambda m, mc, nc: g.lin(8960, 1536, m, 131, mc, nc, f"down_m{m}_mc{mc}_nc{nc}", ks=8)
        return {'tuned': [mk(m, 672, 512) for m in ROWS], 'bal512': [mk(m, blocks(m, 672), 512) for m in ROWS],
                'bal256': [mk(m, blocks(m, 864), 256) for m in ROWS]}
    if op == 'o':     # 1536 -> 1536, tile-order in, f32 + residual out
        mk = lambda m, mc, nc: g.lin(1536, 1536, m, 131, mc, nc, f"o_m{m}_mc{mc}_nc{nc}")
        return {'tuned': [mk(m, 1344, 256) for m in ROWS], 'bal256': [mk(m, blocks(m, 1344), 256) for m in ROWS],
                'bal512': [mk(m, blocks(m, 1024), 512) for m in ROWS], 'bal128': [mk(m, blocks(m, 1344), 128) for m in ROWS]}
    if op == 'attn':  # self-attention, 12 heads x 128, all 5,280 keys; the kernel picks its own block sizes
        def mk(m):
            t = g.attn26(12, 128, m, 5280, f"attn_m{m}_k5280").split(); t[15] = '37'; return ' '.join(t)
        return {'auto': [mk(m) for m in ROWS if m % 32 == 0 or m == 2640]}
    if op == 'split':  # the feed-forward pair with part of the work taken away: fewer rows, or fewer hidden units
        up = lambda m, h, mc, nc: g.lin(1536, h, m, 277, mc, nc, f"up_m{m}_h{h}_mc{mc}_nc{nc}", act=2)
        dn = lambda m, h, mc, nc: g.lin(h, 1536, m, 131, mc, nc, f"down_m{m}_h{h}_mc{mc}_nc{nc}", ks=8)
        rows = [up(2640, 8960, 1344, 128), dn(2640, 8960, 672, 512), up(2208, 8960, 2208, 64), dn(2208, 8960, 576, 512),
                up(2016, 8960, 2016, 64), dn(2016, 8960, 672, 512)]
        hid = [x for h in HID for x in (up(2640, h, 1344, 128), dn(2640, h, 672, 512))]
        return {'rows': rows, 'hid': hid}
if __name__ == '__main__':
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    ref = {l.split()[-1].split('_')[0]: l.split()[:28] for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'steps', 'mg2_fuse9.txt'))}
    # self-check: at 2,640 rows the tuned family is the committed step (name aside)
    assert fam('up')['tuned'][-1].split()[:28] == ref['upgelu'], (fam('up')['tuned'][-1].split()[:28], ref['upgelu'])
    assert fam('down')['tuned'][-1].split()[:28] == ref['down'] and fam('o')['tuned'][-1].split()[:28] == ref['o']
    assert fam('attn')['auto'][-1].split()[:28] == ref['attn']
    for op in ('up', 'down', 'o', 'attn', 'split'):
        for f, L in fam(op).items():
            open(os.path.join(out, f"shape_{op}_{f}.txt"), 'w').write('\n'.join(L) + '\n')
            print(op, f, len(L), 'steps')
