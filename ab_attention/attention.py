"""AB-Attention and explicit sampling-plan reuse."""
import math
from typing import NamedTuple

import torch

_LSE_BUDGET_BYTES = 1536 * 1024 * 1024


class SamplePlan(NamedTuple):
    """Read-only SIP sample ids (int32) and log2(1/pi) weights (float32), shape [rows, pages, 32]."""

    descriptor: torch.Tensor
    log_weights: torch.Tensor


@torch.no_grad()
def build_plan(q, k, *, sample_pages=64, seed=42):
    """Score KV4 blocks with IBCS and draw ``sample_pages * 32`` blocks per 128-query block via SIP."""
    sample_pages = int(sample_pages)
    if q.ndim != 4 or q.shape != k.shape or q.shape[2] % 4:
        raise ValueError("Q/K must match [B,H,N,D] with N divisible by 4")
    if sample_pages <= 0:
        raise ValueError("sample_pages must be positive")
    if sample_pages * 128 >= q.shape[2]:
        raise ValueError("sampled key count must be smaller than the sequence length")
    from . import _C as ops

    batch_heads = q.shape[0] * q.shape[1]
    tokens, dim = q.shape[2:]
    q_blocks = math.ceil(tokens / 128)
    rows, samples = batch_heads * q_blocks, sample_pages * 32

    # Draw all offsets before chunking so chunk size never affects the sampling sequence.
    offsets = torch.rand(rows, device=q.device, generator=torch.Generator(device=q.device).manual_seed(seed))
    flat_q, flat_k = q.reshape(batch_heads, tokens, dim), k.reshape(batch_heads, tokens, dim)
    heads_per_chunk = max(1, min(batch_heads, _LSE_BUDGET_BYTES // (q_blocks * 8 * (tokens // 4) * 2)))
    sampled = torch.empty((rows, samples), dtype=torch.int32, device=q.device)
    log_weights = torch.empty((rows, samples), dtype=torch.float32, device=q.device)

    for start in range(0, batch_heads, heads_per_chunk):
        stop = min(batch_heads, start + heads_per_chunk)
        first, last = start * q_blocks, stop * q_blocks
        scores = ops.ibcs(
            flat_q[start:stop].unsqueeze(0).contiguous(),
            flat_k[start:stop].unsqueeze(0).contiguous(),
        )
        ops.sip(scores, offsets[first:last], sampled[first:last], log_weights[first:last])

    return SamplePlan(sampled.reshape(rows, sample_pages, 32), log_weights.reshape(rows, sample_pages, 32))


@torch.no_grad()
def apply_plan(q, k, v, plan, *, return_lse=False):
    """Run weighted sparse attention through the Hopper FlashInfer paged backend."""
    from .flashinfer_backend import paged_attention

    return paged_attention(q, k, v, *plan, return_lse=return_lse)


@torch.no_grad()
def ab_attention(q, k, v, *, sample_pages=64, seed=42):
    """AB-Attention with a fresh sampling plan; output matches Q's shape and dtype."""
    return apply_plan(q, k, v, build_plan(q, k, sample_pages=sample_pages, seed=seed))
