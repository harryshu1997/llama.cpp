"""lin8_split4.py LAYER OP..: an 8-bit weight is 16 * high + low, two 4-bit products. Error of the layer's output (weights only, GPTQ, from the calibration statistics, relative) if the low half is computed
for the most important share P of the inputs only; in the mixed (Hadamard) inputs of the kernel and in the plain ones. Groups of 32 inputs = one tile of the matrix unit."""
import sys,time,numpy as np,torch
W0="/mnt/data_h16t/zs89458/llama.cpp-wm-fastest-20261228/research_dev/wm"; sys.path.insert(0,W0); G="/mnt/data_h16t/zs89458/claude-scratch/wm-fast/int8/"
import model_export as me
from lin8_calib import rot
torch.set_num_threads(14); i=int(sys.argv[1]); z=torch.load(G+f"calib/gq_{i%3}.pt",mmap=True); A=[torch.load(G+f"hess2_{c}.pt",mmap=True) for c in "ab"]
def gp(W,U,p,low,clip,B=128):  # low: bool per input, True = 8 bits
    s=W.abs().amax(1,keepdim=True).clamp(min=1e-12)*clip/7.5; W=W[:,p].clone(); lo=low[p]; K=W.shape[1]; Q=torch.zeros_like(W)
    for a in range(0,K,B):
        b=min(a+B,K); D=torch.zeros_like(W[:,a:b])
        for j in range(a,b):
            t=s/16 if lo[j] else s; q=(W[:,j:j+1]/t).round().clamp(*((-128,127) if lo[j] else (-8,7)))*t; e=(W[:,j:j+1]-q)/U[j,j]; Q[:,j:j+1]=q; D[:,j-a:j-a+1]=e; W[:,j:b]-=e@U[j:j+1,j:b]
        W[:,b:]-=D@U[a:b,b:]
    R=torch.zeros_like(Q); R[:,p]=Q; return R
for op in sys.argv[2:]:
    L="%02d."%i; ins={"self_attn.k":"self_attn.q","self_attn.v":"self_attn.q"}.get(op,op); nm=L+ins; H=sum(a["H"][nm] for a in A).double()
    for q in range(4): S,k=[sum(a["MU"][q,nm][j] for a in A) for j in (0,1)]; H-=torch.outer(S,S)/k
    f=z["f",nm].float() if ("f",nm) in z else torch.ones(H.shape[0]); pl=z["pl",nm] if ("pl",nm) in z else None
    W=torch.from_numpy(np.asarray(me.g(f"blocks.{i}.{op}.weight"),np.float32))/f; W=W[torch.linspace(0,W.shape[0]-1,256).long()]; H0=(H*f*f[:,None]).float()
    for basis in ("mixed","plain"):
        X,R=(rot(rot(H0,pl).T,pl),rot(W,pl)) if basis=="mixed" else (H0,W); K=R.shape[1]; E0=float(((R@X)*R).sum())
        Hd=X.double(); Hd=Hd+torch.eye(K,dtype=Hd.dtype)*Hd.diag().mean()*.01; p=Hd.diag().argsort(descending=True); U=torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(Hd[p][:,p])),upper=True).float(); del Hd
        imp=X.diag(); order=imp.argsort(descending=True); r=[]  # one step size per output: a wrong bit costs the energy of its input
        for P in (0,.125,.25,.5,.75,1):
            low=torch.zeros(K,dtype=torch.bool); low[order[:int(P*K)//32*32]]=True
            r.append(min(float((((Q-R)@X)*(Q-R)).sum()) for Q in (gp(R,U,p,low,c) for c in ((1.,) if P==1 else (.8,.6)))))
        print(nm[:3]+op,basis,"energy in the top quarter of the inputs %.2f |"%float(imp[order[:K//4]].sum()/imp.sum())," ".join("P %.3g: %.2e (%.1fx)"%(P,(e/E0)**.5,(e/r[-1])**.5) for P,e in zip((0,.125,.25,.5,.75,1),r)),flush=True)
