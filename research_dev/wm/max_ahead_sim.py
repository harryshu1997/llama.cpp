"""Can the softmax's row maximum be known before the scores are read?   RAWP=raw_SCENE_p.pt max_ahead_sim.py SCENE
Layers 4 / 14 / 24, base-2 scores as in the kernel. Three sources for an estimate of the row maximum m of pass 5:
(a) the same row one denoising pass earlier (pass 4); (b) the running maximum of the key blocks before (1344 keys each, as in the layer's attention), first block: its own;
(c) the bound |q| * max|k| from the norms. For each: how far the estimate is from m, and what the softmax loses when it uses the estimate as its reference
(exact arithmetic otherwise; a value is 0 when s - estimate <= -15, fp16 overflows when s - estimate > 14 or the row's sum of 2 * 2^(s - estimate) > 65504)."""
import os, sys, json, torch
def loss(s, ref, y, v):  # error of probabilities x values with the reference ref [H, L, 1] instead of the row maximum; share of rows that overflow in fp16
    d = s - ref; w = torch.where(d > -15, torch.exp2(d), torch.zeros_like(d)); over = (d.amax(-1) > 14) | (2 * w.sum(-1) > 65504); p = w / w.sum(-1, keepdim=True).clamp(min=1e-30)
    return float(((p @ v - y).pow(2).sum() / y.pow(2).sum()).sqrt()), float(over.float().mean())
t = loss(torch.tensor([[[0., -1., -20.]]]), torch.tensor([[[0.]]]), torch.tensor([[[2 / 3]]]), torch.tensor([[[1.], [0.], [5.]]])); assert abs(t[0]) < 1e-6 and t[1] == 0, t  # the key at -20 is dropped, p = 2/3, 1/3
if __name__ == "__main__" and len(sys.argv) > 1:
    HERE = os.path.dirname(os.path.abspath(__file__)); torch.set_num_threads(32); R = torch.load(os.environ["RAWP"])  # the capture of cap.py (claude-scratch/wm-fast/int8/a3d/raw_SCENE_p.pt); out = {}
    S = lambda ps, lay: (lambda q, k, v: (q.float() @ k.float().transpose(1, 2) / q.shape[-1] ** .5 * 1.44269504, q.float(), k.float(), v.float()))(*R[ps, lay, "qkv"])
    pct = lambda x: {n: round(float(x.flatten().float().kthvalue(max(1, int(x.numel() * f))).values), 3) for n, f in (("p50", .5), ("p99", .99), ("p99.9", .999), ("max", 1))}
    for lay in (4, 14, 24):
        s, q, k, v = S(5, lay); m = s.amax(-1, keepdim=True); y = torch.softmax(s / 1.44269504, -1) @ v; o = {"exact_floor": loss(s, m, y, v)}
        mp = S(4, lay)[0].amax(-1, keepdim=True); o["prev_pass"] = dict(abs_diff=pct((mp - m).abs()), under=pct(m - mp), loss=loss(s, mp, y, v), loss_minus2=loss(s, mp - 2, y, v), loss_plus2=loss(s, mp + 2, y, v))
        b = torch.stack([s[..., a:a + 1344].amax(-1) for a in range(0, s.shape[-1], 1344)], -1); run = b.cummax(-1).values  # [H, L, blocks]
        rise = torch.cat([torch.zeros_like(b[..., :1]), b[..., 1:] - run[..., :-1]], -1).clamp(min=0)  # how far a block's largest score is above the reference it would use
        o["block_before"] = dict(rise_largest_of_row=pct(rise.amax(-1)), rows_rising=float((rise.amax(-1) > 0).float().mean()), first_block_below_m=pct(m.squeeze(-1) - b[..., 0]))
        ref = torch.cat([run[..., :1], run[..., :-1]], -1).repeat_interleave(1344, -1)[..., :s.shape[-1]]  # per key: the reference its block uses
        d = s - ref; o["block_before"]["overflow_rows"] = float((d.amax(-1) > 14).float().mean())
        bound = q.norm(dim=-1, keepdim=True) * k.norm(dim=-1).amax(-1)[:, None, None] / q.shape[-1] ** .5 * 1.44269504; o["norm_bound"] = dict(above_m=pct(bound - m), loss=loss(s, bound, y, v))
        out[lay] = o; print(lay, json.dumps(o), flush=True)
    json.dump(out, open(HERE + f"/mahead_{sys.argv[1]}.json", "w"), indent=1)
