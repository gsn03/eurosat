"""Permutation is a function of image index, scale and repeat only."""
import numpy as np
import torch

SIZES=(32,16,8,4,1)


def disrupt(x,ids,side,rep=0,mode='shuffle'):
    if side not in SIZES or x.shape[2:]!=(64,64):
        raise ValueError(side)
    n=64//side
    b,c=x.shape[:2]
    tiles=x.reshape(b,c,n,side,n,side).transpose(3,4).reshape(b,c,n*n,side,side)
    indices=[]
    for i in ids:
        rng=np.random.default_rng([2026,int(i),side,rep])
        if mode=='shift':
            # rigid cyclic translation, preserving neighbors except at wrap
            dy,dx=divmod(int(rng.integers(1,n*n)),n)
            perm=np.roll(np.arange(n*n).reshape(n,n),(dy,dx),(0,1)).flatten()
        elif mode=='shuffle':
            perm=rng.permutation(n*n)
            while np.array_equal(perm,np.arange(n*n)):
                perm=rng.permutation(n*n)
        else:
            raise ValueError(mode)
        indices.append(perm)
    ix=torch.as_tensor(np.stack(indices),device=x.device)
    v=tiles.gather(2,ix[:,None,:,None,None].expand_as(tiles))
    return v.reshape(b,c,n,n,side,side).transpose(3,4).reshape_as(x)


def seams(x,side):
    # Same hidden grid on the original and the shuffled image.
    if side<4:
        raise ValueError(side)
    y=x.clone()
    y[:,:,side::side,:]=0
    y[:,:,:,side::side]=0
    return y
