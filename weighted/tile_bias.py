"""Range-local Spark logit corrections for the experimental SM70 SOL path."""
from functools import lru_cache
from pathlib import Path
import torch

@lru_cache(maxsize=1)
def tile_operator():
    if not hasattr(torch.ops.h3_spark_tile_lab,"weighted_range"):
        torch.ops.load_library(str(Path(__file__).resolve().parent/"native/h3_spark_tile_lab.dll"))
    return torch.ops.h3_spark_tile_lab.weighted_range

def prepare_moments(q2,key_variance,head_dim):
    # Scale before converting so the FP16 GEMM accumulates the actual natural-log correction.
    return (q2*(.5/head_dim)).half(),key_variance.half().transpose(-1,-2)

def range_log_bias(moments,bias,start,count):
    query,key=moments
    correction=(query[...,start:start+count,:]@key).clamp_(0.,.5)
    return correction.float().add_(bias.unsqueeze(-2)).contiguous()

