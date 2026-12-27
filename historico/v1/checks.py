from run import *
torch.set_num_threads(3)
assert len(JOBS)==96
x=torch.arange(3*64*64).view(1,3,64,64).expand(2,-1,-1,-1)
for s in SIZES:
    p=disrupt(x,[120,121],s)
    assert torch.equal(p[:1],disrupt(x[:1],[120],s))
    assert torch.equal(p.flatten(2).sort().values,x.flatten(2))
    assert torch.all(p[:,1]-p[:,0]==4096)
    assert not torch.equal(x,p)
    if s>1:
        assert torch.all(p[:,:,:,1::s]-p[:,:,:,0::s]==1)
for m in sorted(set(r['model'] for r in JOBS.values())):
    model=Net(m)
    f,c=model(torch.randn(2,3,64,64))
    assert f.shape==(2,10) and c.shape==(2,4)
    (f.mean()+c.mean()).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    print(m,'OK')
