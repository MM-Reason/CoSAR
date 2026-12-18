"""MiniCPM-o 4.5 as a streaming CoSAR backbone (env savr_hf451: transformers 4.51.3, peft 0.15.2).

Each 0.5 s chunk is encoded on its own: the processor expands '(<image>./</image>)' per frame and '(<audio>./</audio>)'
for the chunk audio, get_vllm_embedding / get_omni_embedding of the remote code replace the placeholder embeddings by
the SigLIP and Whisper features, and the language model (Qwen3, model.llm) consumes the embeddings with a DynamicCache
and 1-D positions. Tokens inside image_bound are visual (time of their frame), tokens inside audio_bounds are audio
(spread evenly over the chunk), the tag tokens are text."""
from contextlib import contextmanager

import numpy as np
import torch
from PIL import Image

from ..prior import AUDIO, TEXT, VISUAL
from .base import Backbone, Segment
from .hf_common import add_lora, cache_len, crop, new_dynamic_cache, spread_times, use_cosar_attention

IMG, AUD = "(<image>./</image>)", "(<audio>./</audio>)"


class MiniCPMoBackbone(Backbone):
    name = "minicpmo45"
    PREFIX = "<|im_start|>user\nYou are wearing smart glasses that stream live first-person video with sound.\n"
    READOUT = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    # The language model is Qwen3 with a native thinking block: reasoning is generated inside <think> and the option
    # letter is read right after </think>, as after READOUT.
    REASON_OPEN = "<|im_end|>\n<|im_start|>assistant\n<think>\n"
    REASON_CLOSE = "\n</think>\n\n"
    STOP_TOKENS = ("</think>", "<|im_end|>", "<|endoftext|>")

    def __init__(self, path, cfg):
        super().__init__()
        from transformers import AutoModel, AutoProcessor
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        cls = get_class_from_dynamic_module("modeling_minicpmo.MiniCPMO", path)
        if not hasattr(cls, "all_tied_weights_keys"):
            cls.all_tied_weights_keys = {}
        m = AutoModel.from_pretrained(path, trust_remote_code=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
                                      init_vision=True, init_audio=True, init_tts=False)
        self.proc = AutoProcessor.from_pretrained(path, trust_remote_code=True)
        self.tok = self.proc.tokenizer
        for p in m.parameters():
            p.requires_grad_(False)
        self.mm = m
        llm = m.llm
        use_cosar_attention(llm.config)
        # get_peft_model injects the adapters in place; m.llm stays the bare Qwen3ForCausalLM because the remote code
        # reads m.llm.model.embed_tokens, which a PeftModel would resolve to the inner CausalLM.
        self.llm = add_lora(llm, cfg) if cfg.get("lora", True) else llm
        base = self.llm.get_base_model() if hasattr(self.llm, "get_base_model") else self.llm
        self.decoder, self.lm_head = base.model, base.lm_head
        c = base.config
        self.d_model, self.n_layers = c.hidden_size, c.num_hidden_layers
        self.n_heads, self.n_kv_heads = c.num_attention_heads, c.num_key_value_heads
        self.head_dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        self.frame_wh = tuple(cfg.get("frame_wh", (576, 324)))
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
        imgs = [Image.fromarray(f).resize(self.frame_wh, Image.BICUBIC) for f in chunk.frames]
        prompt = IMG * len(imgs) + AUD
        inp = self.proc(text=[prompt], images=[imgs] if imgs else None, audios=[[chunk.audio.astype(np.float32)]],
                        audio_parts=None, max_slice_nums=1, use_image_id=False, return_tensors="pt")
        dev = self._dev()
        d = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in inp.items()}
        if isinstance(d.get("pixel_values"), list):
            d["pixel_values"] = [[p.to(dev, dtype=torch.bfloat16) for p in ps] for ps in d["pixel_values"]]
        if torch.is_tensor(d.get("audio_features")):
            d["audio_features"] = d["audio_features"].to(torch.bfloat16)
        emb, _ = self.mm.get_vllm_embedding(d)
        emb = self.mm.get_omni_embedding(d, input_embeddings=emb, chunk_length=getattr(self.mm.config, "audio_chunk_length", 1.0))
        emb = emb[0]
        ids = d["input_ids"][0]
        n = len(ids)
        mod = torch.full((n,), TEXT, dtype=torch.long)
        time = torch.full((n,), float(chunk.t0))
        frame = torch.full((n,), -1, dtype=torch.long)
        for i, b in enumerate(d.get("image_bound", [[]])[0]):
            s, e = int(b[0]), int(b[1])
            mod[s:e], frame[s:e] = VISUAL, frame_offset + i
            time[s:e] = float(chunk.frame_times[i]) if i < len(chunk.frame_times) else chunk.t0
        for b in (d.get("audio_bounds") or [[]])[0]:
            s, e = int(b[0]), int(b[1])
            mod[s:e] = AUDIO
            time[s:e] = spread_times(e - s, chunk.t0, chunk.t1)
            self.audio_token_s = (chunk.t1 - chunk.t0) / max(e - s, 1)
        return Segment(torch.full((n,), -1, dtype=torch.long), mod, time, frame, emb.float().cpu())

    def embed(self, seg):
        dev = self._dev()
        ids = seg.ids.to(dev)
        e = self.decoder.embed_tokens(ids.clamp_min(0))
        if seg.embeds is not None:
            e = torch.where((ids < 0)[:, None], seg.embeds.to(dev, e.dtype), e)
        return e

    def layers(self):
        return list(self.decoder.layers)

    def attention_modules(self):
        return [l.self_attn for l in self.decoder.layers]

    def new_cache(self):
        return new_dynamic_cache()

    def cache_len(self, cache):
        return cache_len(cache)

    def crop_cache(self, cache, n):
        return crop(cache, n)

    def run(self, embeds, cache, seg=None):
        cache = self.new_cache() if cache is None else cache
        L = self.cache_len(cache)
        pos = torch.arange(L, L + embeds.shape[0], device=embeds.device)[None]
        out = self.decoder(inputs_embeds=embeds[None], position_ids=pos, past_key_values=cache, use_cache=True)
        return out.last_hidden_state[0], out.past_key_values

    def logits(self, hidden):
        return self.lm_head(hidden.to(self.lm_head.weight.dtype))

    def trainable_parameters(self):
        return [p for n, p in self.llm.named_parameters() if "lora_" in n]

    @contextmanager
    def disable_adapter(self):
        if hasattr(self.llm, "disable_adapter"):
            with self.llm.disable_adapter():
                yield
        else:
            yield
