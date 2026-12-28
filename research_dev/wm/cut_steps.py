# cut_steps.py OUTDIR: the Matrix-Game layer when the GPU computes the last rows of every step that works row by row (all
# but the self-attention; gpu/vk/vkseg.c). cutN_M.txt: one step per op and block-size choice with M rows left on the NPU;
# the fastest choice of each op makes the layer. The self-attention keeps its 2,640 queries and 5,280 keys.
import os, sys
import gen_steps as g
pad = lambda x, q=32: (x + q - 1) // q * q
def blocks(m, n): return pad(-(-m // n))   # n equal row blocks
def ops(m):
    b2, b3, b4 = blocks(m, 2), blocks(m, 3), blocks(m, 4)
    lin = lambda k, n, lay, name, ch, **kw: [g.lin(k, n, m, lay, mc, nc, f"{name}_m{m}_mc{mc}_nc{nc}", **kw) for mc, nc in ch]
    def qkv(mc, nc):
        t = g.lin(1536, 4608, m, 341, mc, nc, f"qkv_m{m}_mc{mc}_nc{nc}", tr=(1536, 3072)); return t
    x = g.attn26(12, 128, m, 257, f"xattn_m{m}_k257").split(); x[15] = '37'
    return ([qkv(b3, 256), qkv(b3, 192), qkv(b2, 64), qkv(b2, 128)]
        + lin(1536, 1536, 131, 'o', [(b2, 256), (b3, 256)]) + lin(1536, 1536, 277, 'xq', [(b3, 256), (b3, 192), (b2, 128)])
        + [' '.join(x)] + lin(1536, 8960, 277, 'up', [(b3, 256), (b4, 256), (m, 64)], act=2)
        + lin(8960, 1536, 131, 'down', [(b3, 512), (b4, 512), (b3, 256)], ks=8))
if __name__ == '__main__':
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    here = os.path.dirname(os.path.abspath(__file__))
    ref = {l.split()[-1].split('_')[0]: l.split()[:-1] for l in open(os.path.join(here, 'steps', 'mg2_fuse11.txt'))}
    # self-check: at 2,640 rows the committed steps come out (block sizes, params 10 and 11, aside)
    got = {l.split()[-1].split('_')[0]: l.split()[:-1] for l in ops(2640)}
    for a, b in (('qkv', 'qkv'), ('o', 'o'), ('xq', 'xq'), ('xattn', 'xattn'), ('up', 'upgelu'), ('down', 'down')):
        x, y = got[a][:], ref[b][:]; x[17:19] = y[17:19] = []; assert x == y, (a, x, y)
    for m in (2208, 2144, 2080):
        open(os.path.join(out, f"cutN_{m}.txt"), 'w').write('\n'.join(ops(m)) + '\n')
