"""Qwen2.5-Omni-7B and Qwen3-Omni-30B-A3B (thinker only) as streaming CoSAR backbones (env savrb, transformers 5.x).

Each 0.5 s chunk is processed on its own: one image placeholder per frame and one audio placeholder for the chunk
audio go through the processor, the thinker's image and audio encoders give the embeddings, and the text model of the
thinker consumes them with a DynamicCache. Positions follow TMRoPE on the stream clock: a chunk starts at the next free
position p0; a visual token gets (p0 + round(r * pps), p0 + row, p0 + col) and an audio token p0 + round(r * pps) in
all three components, with r the time since the chunk start and pps the position ids per second of the config;
text tokens advance all three components by one. Qwen3-Omni's DeepStack features of the vision encoder are passed with
visual_pos_masks when the text model accepts them."""
import inspect
from contextlib import contextmanager

import numpy as np
import torch

from ..prior import AUDIO, TEXT, VISUAL
from .base import Backbone, Segment
from .hf_common import add_lora, cache_len, crop, new_dynamic_cache, spread_times, use_cosar_attention


class StreamCache:
    def __init__(self, kv):
        self.kv, self.next_pos, self.pos_hist = kv, 0, []

    def get_seq_length(self):
        return self.kv.get_seq_length()


class QwenOmniBackbone(Backbone):
    PREFIX = ("<|im_start|>system\nYou are wearing smart glasses that stream live first-person video with sound.<|im_end|>\n"
              "<|im_start|>user\n")
    READOUT = "<|im_end|>\n<|im_start|>assistant\n"

    def __init__(self, path, cfg):
        super().__init__()
        self.name = cfg.get("name", "qwen_omni")
        if "qwen3" in self.name:
            from transformers import Qwen3OmniMoeForConditionalGeneration as M, Qwen3OmniMoeProcessor as P
        else:
            from transformers import Qwen2_5OmniForConditionalGeneration as M, Qwen2_5OmniProcessor as P
        full = M.from_pretrained(path, dtype=torch.bfloat16, device_map=cfg.get("device_map", "cuda"))
        if hasattr(full, "disable_talker"):
            full.disable_talker()
        th = full.thinker if hasattr(full, "thinker") else full
        for p in th.parameters():
            p.requires_grad_(False)
        self.proc = P.from_pretrained(path)
        self.tok = self.proc.tokenizer
        self.th = th
        # transformers >= 5 nests the text decoder as thinker.model.language_model
        inner = th.model
        text_model = getattr(inner, "language_model", inner)
        use_cosar_attention(text_model.config)
        if cfg.get("lora", True):
            # peft >= 0.17 wraps the fused MoE expert weights of Qwen3-Omni in ParamWrapper, which rejects dropout
            lcfg = dict(cfg, lora_dropout=0.0) if "qwen3" in self.name else cfg
            text_model = add_lora(text_model, lcfg)
            if hasattr(inner, "language_model"):
                inner.language_model = text_model
            else:
                th.model = text_model
        self.text_model = text_model
        base = self.text_model.get_base_model() if hasattr(self.text_model, "get_base_model") else self.text_model
        self.decoder, self.lm_head = base, th.lm_head
        c = base.config
        self.d_model, self.n_layers = c.hidden_size, c.num_hidden_layers
        self.n_heads, self.n_kv_heads = c.num_attention_heads, c.num_key_value_heads
        self.head_dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        tc = getattr(full.config, "thinker_config", full.config)
        self.pps = float(cfg.get("position_id_per_seconds", getattr(tc, "position_id_per_seconds", 25)))
        self.max_pixels = int(cfg.get("max_pixels", 224 * 392))
        self.img_tok = getattr(self.proc, "image_token", "<|IMAGE|>")
        self.aud_tok = getattr(self.proc, "audio_token", "<|AUDIO|>")
        self.vb = getattr(self.proc, "vision_bos_token", "<|vision_bos|>")
        self.ve = getattr(self.proc, "vision_eos_token", "<|vision_eos|>")
        self.ab = getattr(self.proc, "audio_bos_token", "<|audio_bos|>")
        self.ae = getattr(self.proc, "audio_eos_token", "<|audio_eos|>")
        self.img_id = self.tok.convert_tokens_to_ids(self.img_tok)
        self.aud_id = self.tok.convert_tokens_to_ids(self.aud_tok)
        self.merge = getattr(getattr(self.proc, "image_processor", None), "merge_size", 2)
        self._deepstack = "deepstack_visual_embeds" in inspect.signature(base.forward).parameters
        self.audio_token_s = None

    def token_id(self, s):
        return self.tok.encode(s, add_special_tokens=False)[0]

    def text(self, text, time):
        ids = torch.tensor(self.tok.encode(text, add_special_tokens=False), dtype=torch.long)
        n = len(ids)
        return Segment(ids, torch.full((n,), TEXT, dtype=torch.long), torch.full((n,), float(time)),
                       torch.full((n,), -1, dtype=torch.long))

    def _dev(self):
        return self.decoder.embed_tokens.weight.device

    @torch.no_grad()
    def encode_chunk(self, chunk, frame_offset=0):
        frames = [np.asarray(f) for f in chunk.frames]
        prompt = (self.vb + self.img_tok + self.ve) * len(frames) + self.ab + self.aud_tok + self.ae
        kw = dict(text=[prompt], audio=[chunk.audio.astype(np.float32)], return_tensors="pt")
        if frames:
            kw.update(images=frames, images_kwargs=dict(max_pixels=self.max_pixels))
        inp = self.proc(**kw)
        dev = self._dev()
        ids = inp["input_ids"][0]
        emb = self.decoder.embed_tokens(ids.to(dev))
        extra = {}
        if frames:
            pv, grid = inp["pixel_values"].to(dev, torch.bfloat16), inp["image_grid_thw"].to(dev)
            out = self.th.get_image_features(pv, grid)
            if hasattr(out, "pooler_output"):
                feats, deep = out.pooler_output, getattr(out, "deepstack_features", None)
            else:
                feats, deep = (out if isinstance(out, tuple) else (out, None))
            feats = torch.cat(feats) if isinstance(feats, (list, tuple)) else feats
            emb[ids.to(dev) == self.img_id] = feats.to(emb.dtype)
            if deep is not None:
                deep = [torch.cat(d) if isinstance(d, (list, tuple)) else d for d in deep]
                extra["deepstack"] = [d.float().cpu() for d in deep]
            grids = inp["image_grid_thw"].tolist()
        else:
            grids = []
        a = self.th.get_audio_features(inp["input_features"].to(dev, torch.bfloat16),
                                       feature_attention_mask=inp["feature_attention_mask"].to(dev))
        a = a.last_hidden_state if hasattr(a, "last_hidden_state") else a
        emb[ids.to(dev) == self.aud_id] = a.reshape(-1, a.shape[-1]).to(emb.dtype)
        n = len(ids)
        mod = torch.full((n,), TEXT, dtype=torch.long)
        time = torch.full((n,), float(chunk.t0))
        frame = torch.full((n,), -1, dtype=torch.long)
        rel = torch.zeros(3, n, dtype=torch.long)
        img_pos = torch.nonzero(ids == self.img_id)[:, 0]
        start = 0
        for i, (t, h, w) in enumerate(grids):
            m = (h // self.merge) * (w // self.merge)
            sl = img_pos[start:start + m]
            start += m
            ft = float(chunk.frame_times[i]) if i < len(chunk.frame_times) else chunk.t0
            mod[sl], time[sl], frame[sl] = VISUAL, ft, frame_offset + i
            k = torch.arange(m)
            r = int(round((ft - chunk.t0) * self.pps))
            rel[0, sl], rel[1, sl], rel[2, sl] = r, k // (w // self.merge), k % (w // self.merge)
        aud_pos = torch.nonzero(ids == self.aud_id)[:, 0]
        mod[aud_pos] = AUDIO
        time[aud_pos] = spread_times(len(aud_pos), chunk.t0, chunk.t1)
        rel[:, aud_pos] = torch.round((time[aud_pos] - chunk.t0) * self.pps).long()[None]
        self.audio_token_s = (chunk.t1 - chunk.t0) / max(len(aud_pos), 1)
        extra["rel_pos"] = rel
        return Segment(torch.full((n,), -1, dtype=torch.long), mod, time, frame, emb.float().cpu(), extra)

    def embed(self, seg):
        dev = self._dev()
        ids = seg.ids.to(dev)
        e = self.decoder.embed_tokens(ids.clamp_min(0))
        if seg.embeds is not None:
            e = torch.where((ids < 0)[:, None], seg.embeds.to(dev, e.dtype), e)
        return e

    def _positions(self, seg, cache):
        """(3, n) positions continuing the stream; multimodal runs use their relative TMRoPE layout."""
        n = len(seg)
        pos = torch.zeros(3, n, dtype=torch.long)
        rel_list = (seg.extra or {}).get("rel_pos")
        rel_iter = iter(rel_list if isinstance(rel_list, list) else ([rel_list] if rel_list is not None else []))
        p, i = cache.next_pos, 0
        while i < n:
            if seg.ids[i] >= 0:
                pos[:, i] = p
                p += 1
                i += 1
                continue
            j = i
            while j < n and seg.ids[j] < 0:
                j += 1
            rel = next(rel_iter)
            pos[:, i:j] = p + rel[:, : j - i]
            p = int(pos[:, i:j].max()) + 1
            i = j
        cache.next_pos = p
        return pos

    def layers(self):
        return list(self.decoder.layers)

    def attention_modules(self):
        return [l.self_attn for l in self.decoder.layers]

    def new_cache(self):
        return StreamCache(new_dynamic_cache())

    def cache_len(self, cache):
        return 0 if cache is None else cache_len(cache.kv)

    def crop_cache(self, cache, n):
        crop(cache.kv, n)
        while cache.pos_hist and cache.pos_hist[-1][0] > n:
            cache.pos_hist.pop()
        cache.next_pos = cache.pos_hist[-1][1] if cache.pos_hist else 0
        return cache

    def run(self, embeds, cache, seg=None):
        cache = self.new_cache() if cache is None else cache
        L0 = self.cache_len(cache)
        pos = self._positions(seg, cache).to(embeds.device)
        kw = {}
        if self._deepstack and seg.extra and seg.extra.get("deepstack") is not None:
            deep = seg.extra["deepstack"]
            deep = deep if isinstance(deep[0], torch.Tensor) else [torch.cat(x) for x in zip(*deep)]
            kw = dict(visual_pos_masks=self._vmask(seg)[None].to(embeds.device),
                      deepstack_visual_embeds=[d.to(embeds.device, embeds.dtype) for d in deep])
        out = self.decoder(inputs_embeds=embeds[None], position_ids=pos[:, None], past_key_values=cache.kv, use_cache=True, **kw)
        cache.pos_hist.append((L0 + embeds.shape[0], cache.next_pos))
        return out.last_hidden_state[0], cache

    @staticmethod
    def _vmask(seg):
        return seg.modality == VISUAL

    def logits(self, hidden):
        return self.lm_head(hidden.to(self.lm_head.weight.dtype))

    def trainable_parameters(self):
        return [p for n, p in self.text_model.named_parameters() if "lora_" in n]

    @contextmanager
    def disable_adapter(self):
        if hasattr(self.text_model, "disable_adapter"):
            with self.text_model.disable_adapter():
                yield
        else:
            yield
