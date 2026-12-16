"""FP32 linear inference with Triton's three-product TF32 decomposition.

Unlike plain TF32, tf32x3 reconstructs the FP32 product with three Tensor Core
products. Inputs, outputs and accumulation stay FP32. This is not bitwise
identical to cuBLAS FP32, so per-model logit/probability parity is mandatory.
Small classifiers and unsupported inputs retain torch's original F.linear.
"""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["M"])
def _linear(X,W,B,Y,M,N:tl.constexpr,K:tl.constexpr,
            HAS_BIAS:tl.constexpr, BM:tl.constexpr=64, BN:tl.constexpr=64, BK:tl.constexpr=32):
    mi=tl.program_id(0)*BM+tl.arange(0,BM)
    ni=tl.program_id(1)*BN+tl.arange(0,BN)
    ki=tl.arange(0,BK)
    accum=tl.full((BM,BN),0,tl.float32)
    for block in range(tl.cdiv(K,BK)):
        kk=block*BK+ki
        x=tl.load(X+mi[:,None]*K+kk[None,:],(mi[:,None]<M)&(kk[None,:]<K),other=0)
        w=tl.load(W+ni[None,:]*K+kk[:,None],(ni[None,:]<N)&(kk[:,None]<K),other=0)
        accum=tl.dot(x,w,accum,input_precision='tf32x3')
    if HAS_BIAS:
        bias=tl.load(B+ni,ni<N,other=0)
        accum=accum+bias[None,:]
    tl.store(Y+mi[:,None]*N+ni[None,:],accum,(mi[:,None]<M)&(ni[None,:]<N))


def install_fast_linear():
    import torch.nn.functional as F
    if getattr(F.linear,'_native_fast_linear',False):
        return
    original=F.linear
    def linear(x,weight,bias=None):
        if (not x.is_cuda or x.dtype!=torch.float32 or weight.dtype!=torch.float32 or
            torch.is_grad_enabled() or weight.ndim!=2 or weight.shape[0]<64 or
            not weight.is_contiguous() or x.numel()==0 or x.shape[-1]!=weight.shape[1]):
            return original(x,weight,bias)
        flat=x.reshape(-1,x.shape[-1]).contiguous()
        m,k=flat.shape; n=weight.shape[0]
        result=torch.empty((m,n),device=x.device,dtype=torch.float32)
        _linear[(triton.cdiv(m,64),triton.cdiv(n,64))](
            flat,weight,bias if bias is not None else result,result,m,n,k,bias is not None,
            num_warps=4,num_stages=3)
        return result.reshape(*x.shape[:-1],n)
    linear._native_fast_linear=True
    F.linear=linear
