import torch,os
from torch import nn, distributed as dist
from shard import partition
dist.init_process_group('gloo')
torch.manual_seed(42)
m=nn.Sequential(nn.Linear(64,128,bias=False),nn.GELU(),nn.Linear(128,64,bias=False)).requires_grad_(False)
x=torch.randn(8+dist.get_rank(),64,requires_grad=True)
y=m(x)
y.sum().backward()
g=x.grad.clone()
x.grad=None
partition(m)
from torch.utils.checkpoint import checkpoint
z=checkpoint(m,x,use_reentrant=False)
z.sum().backward()
assert torch.equal(y,z) and torch.equal(x.grad,g)
print('passed',dist.get_rank())
dist.destroy_process_group()
