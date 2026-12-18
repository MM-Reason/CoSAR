# External streaming baselines: VideoLLM-online and Dispider

Run from the official code; nothing here was executed (no GPU, no weights). Sources read: GitHub READMEs and source of
`showlab/videollm-online` (demo/inference.py, demo/cli.py) and `Mark12Ding/Dispider` (branch `master`: stream_inference.py,
dispider/streaming/{dispider_adapter,session}.py). `parse_args`/`models` of videollm-online and `types.py`/`source.py` of
Dispider were not read.

Input requests: JSONL with `rid, video, clip_t0, tau_q, question, options, max_wait_s` (extra fields `gid, k, timing` are
copied to the output). Output rows: `gid, k, timing, tau_q, answer_pred, tau, method` plus `rid, responded, raw_response`.
Times are absolute (`tau = clip_t0 + stream time`). If the model never responds, `tau = tau_q + max_wait_s`, the answer is
the mapped last response (or `A`), and `responded=false`.
Answer mapping (`common.map_response_to_letter`): first standalone letter among the option letters (an "A" followed by a
lowercase word is read as an article), else the option text closest to the response (containment or difflib ratio >= 0.5), else "".

## VideoLLM-online (LIVE)
- Repo: https://github.com/showlab/videollm-online. Checkpoint: `chenjoya/videollm-online-8b-v1plus` (PEFT adapter) on
  `meta-llama/Meta-Llama-3-8B-Instruct` (gated). Vision: `google/siglip-large-patch16-384`.
- Env: python >= 3.10; README tested `transformers==4.55.4`, `torch==2.7.1+cu128` (2025-09-03 note); flash-attn optional (`--attn sdpa`).
- Native stream: 2 fps, 384x384 with zero padding (we resample with ffmpeg: fps filter, scale, pad).
- Query: `LiveInfer.input_query_stream(query, video_time=t)` queues `(t, query)`; it is applied as a user turn when the stream reaches t.
- Trigger: after each frame, the next-token distribution is read; the frame-interval token is kept only if its probability is
  >= 0.725 (hard-coded), otherwise the model answers. tau = stream time of the first response at or after tau_q.
- Loop (as in demo/cli.py): `input_video_stream(i / fps)` then `liveinfer()`, one call per frame, 0.5 s per step.
- Audio (`audio_caption`, our adaptation): captions of 2 s windows ending before tau_q are queued as user turns
  `[Audio at Ts] ...` at their time (replies discarded); the caption ending exactly at tau_q is prefixed to the question.
  Captions after tau_q are not inserted (every queued text is a user turn that forces a reply). `none`: video only.
- Check on a GPU first:
  1. `from demo.inference import LiveInfer`, with cwd = repo and `sys.argv` set before `LiveInfer()`; flag names `--resume_from_checkpoint`, `--attn_implementation`, `--llm_pretrained` (the last is a guess).
  2. `live.frame_fps`, `live.frame_resolution` are attributes (cli.py uses both), resolution an int.
  3. Our ffmpeg resample matches the repo's `ffmpeg_once` (not read).
  4. `live()` returns exactly one frame step per call and does not busy-wait forever at the last frame.
  5. Reply to the question appears at the step where it is queued, and reply to caption turns is not mistaken for it.
  6. `torchvision.io.read_video` works in torchvision 0.22 (needs `av`).
  7. Response text format `(Video Time = Ts) Assistant: ...` is stripped by regex; generation length limited by the 100-slot buffer.
  8. Does the model answer with a letter given the multiple-choice prompt, or narrate? Check `raw_response` on a few items.

## Dispider
- Repo: https://github.com/Mark12Ding/Dispider (default branch `master`). Checkpoint: `Mar2Ding/Dispider` (4 shards + `perception_decision/`).
- Env (README): python 3.10, CUDA 12.1, torch 2.2.0, flash-attn 2.5.9.post1, transformers 4.41.2, accelerate 0.27.2, decord.
  Transformers 4.41.2 has no Qwen2-Audio, so captions are precomputed in the videollm-online env (`audio_captions.py`) and passed via `--captions`.
- Stream: windows of 16 frames, default 16 s (1 fps), at most 8 history windows. Decision (Qwen2-1.5B head, threshold 0.0 on the score)
  runs at each window end; Reaction (Qwen2-7B) generates after a trigger. Events carry `timestamp_s` of the window.
- Query: fixed at adapter construction (`DispiderStreamingAdapter(runtime, question, ...)`), no later query API. We build one adapter per
  request, discard events before tau_q, and take the first event at or after tau_q. The model therefore knows the question before tau_q. tau has the granularity of the window (`--window_seconds`).
- Audio (`audio_caption`, our adaptation): before each 2 s chunk is pushed, `adapter.question` is rebuilt as question plus captions ended so far; decision KV cache off.
- Check on a GPU first:
  1. `from dispider.streaming import DispiderStreamingAdapter, ReleasedPerceptionDecisionReactionBackend`; `from_pretrained(ckpt, device=, device_map=, generation_kwargs=, cache_oracle_atol=, cache_fallback_margin=)` as in stream_inference.py.
  2. `push_frames` frame type (we pass a list of HxWx3 uint8 arrays from decord) and `types.py` accepts it; `stream_video_file` in `source.py` shows the intended form.
  3. Assigning `adapter.question` after construction is read by `decide`/`react` (it is a plain attribute in the code read).
  4. Whether the session fires further triggers after an answer, and whether a window ending mid-chunk is handled when pushing 2 s chunks.
  5. `session.flush()` returns the last partial window's event; event timestamp is the window end.
  6. Reaction output with `max_new_tokens=64` is free-form text, so the letter mapping may fall back to string matching.
  7. Frame times: we use 0, 1, 2, ... s relative to the clip; `timeline_origin_s` left at 0.

## Audio captioner
Qwen2-Audio-7B-Instruct, bf16, greedy, 48 new tokens, one sentence per 2 s window, 16 kHz mono from ffmpeg; near-silent windows are labelled "silence".
Check: `Qwen2AudioForConditionalGeneration`, `processor(text=, audios=, sampling_rate=)` keyword (`audios` vs `audio` differs across transformers versions; both are tried), chat-template audio entry format.
