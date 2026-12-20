"""A local negative control: exact one-site Markov bridge marginals on CUDA.

No validation or test observations are included in the transition counts.
Smoothed transitions only emit legal clean token types. As in one-shot
diffusion, each hidden site takes its marginal mode, not a sampled path.
"""
import torch
from representation import MASK, PAD, VOCAB


class LocalBridge:
    @torch.inference_mode()
    def __init__(self, train):
        x = torch.as_tensor(train,dtype=torch.long,device='cuda')
        if x.ndim != 2 or ((x==MASK)|(x==PAD)).any():
            raise ValueError("Expected unpadded clean windows")
        # Exclude transitions over window boundaries.
        counts = torch.bincount((x[:,:-1]*VOCAB+x[:,1:]).reshape(-1),
                                minlength=VOCAB**2).reshape(VOCAB,VOCAB)
        begin = torch.bincount(x[:,0],minlength=VOCAB)
        legal = torch.ones(VOCAB,device=x.device,dtype=torch.float64)
        legal[[PAD,MASK]] = 0
        trans = counts.double()+legal
        self.trans = trans / trans.sum(-1,keepdim=True)
        self.begin = (begin+legal)/(begin+legal).sum()
        size = x.shape[1]
        powers = torch.empty((size+1,VOCAB,VOCAB),device=x.device,dtype=torch.float64)
        powers[0]=torch.eye(VOCAB,device=x.device)
        # Fill ranges by doubling. Each P^(k+j) is P^j times P^k.
        powers[1]=self.trans
        k=1
        while k<size:
            n=min(k,size-k)
            powers[k+1:k+n+1]=powers[1:n+1] @ powers[k]
            k*=2
        self.initial = (self.begin @ powers).float()
        self.left = powers.float()
        self.right = self.left.transpose(1,2).contiguous()

    @torch.inference_mode()
    def __call__(self,tokens,time):
        length=tokens.shape[1]
        pos=torch.arange(length,device=tokens.device).expand_as(tokens)
        missing=tokens==MASK
        left=pos.masked_fill(missing,-1).cummax(1).values
        right=pos.masked_fill(missing,length).flip(1).cummin(1).values.flip(1)
        before=tokens.gather(1,left.clamp_min(0))
        after=tokens.gather(1,right.clamp_max(length-1))
        a=self.left[pos-left,before]
        b=self.right[right-pos,after]
        a=torch.where((left<0).unsqueeze(-1),self.initial[:length],a)
        b=torch.where((right==length).unsqueeze(-1),1.,b)
        # Unnormalised log posterior. Softmax handles the common denominator.
        return (a*b).log()
