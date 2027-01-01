"""What the attention loses when the fraction of d = s - m is rounded to NB bits before the exponential (2^d = exponent from the integer part, one of 2^NB mantissas from the fraction).   RAWP=raw_SCENE_p.pt exp_fix_sim.py SCENE
As in the kernel: base 2, running maximum over key blocks of 896, result 0 below -15, exact rescaling between blocks. Error of probabilities x values against the exact softmax,
layers 4 / 14 / 24 of pass 5. NB = 11 truncated is what the kernel does now (its cubic is exact to the mantissa step). fp32 simulation."""
import os, sys, json, torch
def probs(s, nb, Bc=896, trunc=False):  # normalised probabilities with d rounded to nb fraction bits
    m = torch.full_like(s[..., :1], float("-inf")); L = torch.empty_like(s)
    for a in range(0, s.shape[-1], Bc):
        b = s[..., a:a + Bc]; m = torch.maximum(m, b.amax(-1, keepdim=True)); d = b - m; q = (torch.trunc(d * 2 ** nb) if trunc else torch.round(d * 2 ** nb)) / 2 ** nb
        L[..., a:a + Bc] = torch.where(q >= -15 if not trunc else d > -15, q + m, torch.full_like(q, float("-inf")))  # log2 of the unnormalised probability
    p = torch.exp2(L - L.amax(-1, keepdim=True)); return p / p.sum(-1, keepdim=True)
t = probs(torch.tensor([[0., -0.4, -0.6, -20.]]), 0, 4)[0]; assert torch.allclose(t, torch.tensor([1., 1., .5, 0.]) / 2.5), t  # integer d: -0.4 -> 0, -0.6 -> -1, -20 -> dropped
if __name__ == "__main__" and len(sys.argv) > 1:
    HERE = os.path.dirname(os.path.abspath(__file__)); torch.set_num_threads(32); R = torch.load(os.environ["RAWP"])  # the capture of cap.py (claude-scratch/wm-fast/int8/a3d/raw_SCENE_p.pt); out = {}
    for lay in (4, 14, 24):
        q, k, v = [x.float() for x in R[5, lay, "qkv"]]; s = q @ k.transpose(1, 2) / q.shape[-1] ** .5 * 1.44269504; y = torch.softmax(s / 1.44269504, -1) @ v; n2 = y.pow(2).sum()
        err = lambda p: float(((p @ v - y).pow(2).sum() / n2).sqrt()); o = {"now": err(probs(s, 11, trunc=True))}
        for nb in (0, 1, 2, 3, 4, 5, 6, 7): o[nb] = err(probs(s, nb))
        out[lay] = o; print(lay, " ".join(f"{k}:{100 * e:.3f}%" for k, e in o.items()), flush=True)
    json.dump(out, open(HERE + f"/dfix_{sys.argv[1]}.json", "w"), indent=1)
