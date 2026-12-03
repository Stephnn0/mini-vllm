from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class AttnMetadata:
    is_prefill: bool
    # Flat KV-cache slot for every token in this step: block_id * block_size + offset.
    slot_mapping: torch.Tensor
    # [num_seqs, max_blocks], padded with block 0 (padding is always masked out).
    block_tables: torch.Tensor
    # Prefill: per-seq boundaries of new tokens (q) and full context (k) in the flat batch.
    # Kept as Python lists because the per-seq loop runs on the host anyway.
    cu_seqlens_q: list[int] | None = None
    cu_seqlens_k: list[int] | None = None
    # Decode: number of tokens each sequence attends to, including the new one.
    context_lens: torch.Tensor | None = None


def store_kv(
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    # Cache is [num_blocks, block_size, kv_heads, head_dim]; viewed flat it is one row per slot.
    k_cache.view(-1, *k.shape[1:])[slot_mapping] = k
    v_cache.view(-1, *v.shape[1:])[slot_mapping] = v


def gather_kv(cache: torch.Tensor, block_tables: torch.Tensor) -> torch.Tensor:
    """[num_seqs, max_blocks] block ids -> [num_seqs, max_blocks * block_size, heads, dim]."""
    return cache[block_tables].flatten(1, 2)


def paged_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    meta: AttnMetadata,
) -> torch.Tensor:
    # Write this step's K/V first. Every sequence in the batch is written before any
    # attends, so a prefill can read prefix blocks another sequence in the same batch
    # just filled.
    store_kv(k, v, k_cache, v_cache, meta.slot_mapping)
    if meta.is_prefill:
        return prefill_attention(q, k, v, k_cache, v_cache, meta)
    return decode_attention(q, k_cache, v_cache, meta)


def prefill_attention(q, k, v, k_cache, v_cache, meta: AttnMetadata) -> torch.Tensor:
    n_rep = q.shape[1] // k.shape[1]
    out = torch.empty_like(q)
    for i in range(len(meta.cu_seqlens_q) - 1):
        q_start, q_end = meta.cu_seqlens_q[i], meta.cu_seqlens_q[i + 1]
        seqlen_q = q_end - q_start
        seqlen_k = meta.cu_seqlens_k[i + 1] - meta.cu_seqlens_k[i]
        if seqlen_k == seqlen_q:
            # Nothing cached: plain causal attention over the new tokens.
            ki, vi, mask = k[q_start:q_end], v[q_start:q_end], None
        else:
            # A cached prefix: read the whole context back from the paged cache, and shift
            # the causal mask so new token j (absolute position num_cached + j) sees keys
            # 0..num_cached + j.
            ki = gather_kv(k_cache, meta.block_tables[i : i + 1])[0, :seqlen_k]
            vi = gather_kv(v_cache, meta.block_tables[i : i + 1])[0, :seqlen_k]
            num_cached = seqlen_k - seqlen_q
            rows = torch.arange(seqlen_q, device=q.device)[:, None] + num_cached
            mask = torch.arange(seqlen_k, device=q.device)[None, :] <= rows
        oi = F.scaled_dot_product_attention(
            q[q_start:q_end].transpose(0, 1),
            ki.repeat_interleave(n_rep, dim=1).transpose(0, 1),
            vi.repeat_interleave(n_rep, dim=1).transpose(0, 1),
            attn_mask=mask,
            is_causal=mask is None,
        )
        out[q_start:q_end] = oi.transpose(0, 1)
    return out


def decode_attention(q, k_cache, v_cache, meta: AttnMetadata) -> torch.Tensor:
    num_seqs, num_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[2]
    k = gather_kv(k_cache, meta.block_tables).transpose(1, 2)  # [B, kv_heads, L, d]
    v = gather_kv(v_cache, meta.block_tables).transpose(1, 2)
    mask = torch.arange(k.shape[2], device=q.device)[None, :] < meta.context_lens[:, None]
    # GQA without copying K/V: query head h uses kv head h // n_rep, so group the query
    # heads by kv head and treat the n_rep heads of a group as n_rep "query rows". With a
    # single query token there is no causal structure, so this is exact.
    q = q.view(num_seqs, num_kv_heads, -1, head_dim)
    o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
    return o.reshape(num_seqs, num_heads, head_dim)
