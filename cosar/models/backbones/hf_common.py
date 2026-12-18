"""Shared parts of the Hugging Face backbones: the 'cosar' attention function registered in the transformers
attention interface, LoRA through peft, and the streaming key-value cache.

The attention function computes SDPA for all heads and, in a layer that CoSAR marked with `_cosar = (model, slot)`,
replaces the outputs of the selected heads by cpa_heads() on the same post-RoPE queries and keys (grouped-query
attention: each CPA head reads its key-value head). Only the decoder layers of the language model are switched to it.

Written against transformers 4.51 (MiniCPM-o 4.5, env savr_hf451) and 5.x (Qwen-Omni, env savrb) without access to the
weights on this machine: run scripts/checks/check_backbone.py on a GPU node before any experiment."""
import math

import torch

from ..cpa import cpa_heads, probe_attention

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _sdpa(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    rep = query.shape[1] // key.shape[1]
    k = key.repeat_interleave(rep, 1) if rep > 1 else key
    v = value.repeat_interleave(rep, 1) if rep > 1 else value
    causal = attention_mask is None and query.shape[2] > 1
    if attention_mask is not None and attention_mask.dim() == 4:
        attention_mask = attention_mask[:, :, :, : k.shape[2]]
    if causal and query.shape[2] != k.shape[2]:
        n, L = query.shape[2], k.shape[2]
        attention_mask = torch.ones(n, L, dtype=torch.bool, device=query.device).tril(L - n)
        causal = False
    out = torch.nn.functional.scaled_dot_product_attention(query, k, v, attn_mask=attention_mask, dropout_p=dropout,
                                                           scale=scaling, is_causal=causal)
    return out.transpose(1, 2).contiguous(), None


def cosar_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
    """query (1, H, n, d), key and value (1, H_kv, L, d) after RoPE and the cache update; returns (1, n, H, d)."""
    scaling = scaling if scaling is not None else getattr(module, "scaling", 1.0 / math.sqrt(query.shape[-1]))
    out, w = _sdpa(module, query, key, value, attention_mask, scaling, dropout)
    probe = getattr(module, "_probe", None)
    if probe is not None:
        rep = query.shape[1] // key.shape[1]
        probe_attention(probe, query[0], key[0].repeat_interleave(rep, 0), scaling)
    tag = getattr(module, "_cosar", None)
    if tag is None:
        return out, w
    model, slot = tag
    heads = model.cpa_heads_of(slot)
    rep = query.shape[1] // key.shape[1]
    kv = [h // rep for h in heads]
    n = query.shape[2]
    ctx = model.ctx
    sl = slice(len(ctx) - n, len(ctx))
    o = cpa_heads(query[0, heads].float(), key[0, kv].float(), value[0, kv].float(), model.null_k[slot], model.null_v[slot],
                  ctx, model.prior.log_prior(ctx.mass[sl]), ctx.null_base[sl], scaling, model.prior.form)
    out = out.clone()
    out[0, :, heads] = o.transpose(0, 1).to(out.dtype)
    return out, w


def register_cosar_attention():
    try:
        from transformers import AttentionInterface
        AttentionInterface.register("cosar", cosar_attention)
    except ImportError:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        ALL_ATTENTION_FUNCTIONS["cosar"] = cosar_attention
    try:
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask
        ALL_MASK_ATTENTION_FUNCTIONS.register("cosar", sdpa_mask)
    except ImportError:
        pass


def use_cosar_attention(config):
    register_cosar_attention()
    config._attn_implementation = "cosar"


def add_lora(module, cfg):
    from peft import LoraConfig, get_peft_model
    lc = LoraConfig(r=int(cfg.get("lora_r", 16)), lora_alpha=int(cfg.get("lora_alpha", 32)),
                    lora_dropout=float(cfg.get("lora_dropout", 0.05)), target_modules=cfg.get("lora_targets", LORA_TARGETS),
                    bias="none")
    return get_peft_model(module, lc)


def new_dynamic_cache():
    from transformers import DynamicCache
    return DynamicCache()


def cache_len(cache):
    return 0 if cache is None else int(cache.get_seq_length())


def crop(cache, n):
    if cache is not None and cache_len(cache) > n:
        cache.crop(n - cache_len(cache))  # negative = tokens to drop; transformers 5 rejects a positive max length
    return cache


def spread_times(n, t0, t1):
    return t0 + (torch.arange(n, dtype=torch.float32) + 0.5) * (t1 - t0) / max(n, 1)
