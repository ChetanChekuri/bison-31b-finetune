"""Partition frozen projections only. Trainable adapters stay replicated."""
import torch
from torch import distributed as dist, nn

def gather(w):
    full=w.new_empty((w.size(0)*dist.get_world_size(), w.size(1)))
    dist.all_gather_into_tensor(full,w.contiguous())
    return full

class Frozen(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w):
        ctx.save_for_backward(w)
        return nn.functional.linear(x,gather(w))
    @staticmethod
    def backward(ctx,grad):
        return grad.matmul(gather(ctx.saved_tensors[0])),None

class Partition(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.in_features=layer.in_features
        self.out_features=layer.out_features
        self.weight=nn.Parameter(layer.weight.detach().chunk(dist.get_world_size())[dist.get_rank()].clone(), requires_grad=False)
    def forward(self,x):
        return Frozen.apply(x,self.weight)

def partition(m):
    keys=set()
    for name,layer in list(m.named_modules()):
        if isinstance(layer,nn.Linear) and layer.bias is None and layer.out_features%dist.get_world_size()==0:
            m.set_submodule(name,Partition(layer))
            keys.add(name+'.weight')
    return keys
