"""Give concurrent native TE GEMMs distinct, persistent stream-owned workspaces."""
from functools import lru_cache

class StreamWorkspaceCache:
    def __init__(self,factory,stream_id):
        self.factory=factory;self.stream_id=stream_id
        self.allocate=lru_cache(maxsize=None)(factory)
    def __call__(self,device,ub,grouped_gemm):
        return self.allocate(device,ub,grouped_gemm,self.stream_id(device))

def install():
    import torch
    import importlib
    module=importlib.import_module('transformer_engine.pytorch.cpp_extensions.gemm')
    original=module.get_cublas_workspace
    assert hasattr(original,'__wrapped__'),'Expected native device-keyed workspace factory'
    factory=original.__wrapped__
    def allocate(device,ub,grouped_gemm,stream):return factory(device,ub,grouped_gemm)
    cache=StreamWorkspaceCache(allocate,lambda device:torch.cuda.current_stream(device).cuda_stream)
    module.get_cublas_workspace=cache
    def restore():module.get_cublas_workspace=original
    return restore,cache
