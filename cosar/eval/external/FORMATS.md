# External benchmark formats

Adapters read the layout produced by `scripts/download/download_external.sh` under `$DATA_ROOT/external/<name>`.
The annotation files of every benchmark below were downloaded and parsed on 2026-12-17; the item counts are what the
adapters produce on them (`python -m cosar.eval.external_run --benchmark <name> --root <dir> --check`). The earlier
version of this note, written from dataset cards only, is `FORMATS_v1.md`.

| Adapter | Annotation file | Items | Media layout | Readout | Headline |
|---|---|---|---|---|---|
| dave | `epic.json` (854), `ego4d.json` (1,572) | 2,426 (regular 2,022, no sound 189, incorrect audio 215) | `epic_files/`, `ego4d_files/` from the two zips; json paths relative to root | 5 options, E = none of the above | DAVE (pooled), DAVE-Sync (type regular); `_clean` without EPIC videos of our training pool (1,905 items) |
| mmabench | `mma_bench_va_alignment.jsonl` | 2,712 (visual and audio questions; aligned 762 clips, misaligned 594 clips) | `sources/<ytid>_<start>.mp4` cut by `prepare_mma.py`; misaligned items take audio from the audio source | 4 options built from the 49 classes (gold, other-modality answer, random) | MMA = mean of 4 condition accuracies; `follows_other_modality` |
| avconfusebench (not evaluated) | `avconfusebench_test_m1.json` | 73 (all answers No) | `confused_video/<video_id>.mp4`, only from the authors | Yes / No | muted_acc, yes_rate |
| avhbench | `AVHBench_text.json` (QA json from the Drive link) | 5,302 yes/no (V-driven A 2,290, A-driven V 1,136, matching 1,876); captioning skipped | `videos/<video_id>.mp4` | Yes / No | AVH = mean of 3 task accuracies; per-task F1 and Yes rate |
| phostream | `dataset/phostream_annotations.json` (578 videos) | 5,572 open-ended (instant 1,647, backward 1,123, forward 2,802) | `videos/<video_path>` after `setup_symlinks.py` | free text, judged by `cosar.eval.judge` | PhoStream = mean judge score x 20 over all items, 0 outside the official time window |
| streamingbench_omni | `Omni_Source_Understanding.csv` | 1,000 (250 per task) | `videos/sample_<N>_<Task_Underscored>.mp4` (Scene Understanding: `_1-25` or `_26-50`) | 4 options, clip [0, time_stamp] | overall accuracy |
| dailyomni | `qa.json` | 1,197 | `Videos/<id>/<id>_video.mp4` and `<id>_audio.wav` | 4 options | overall accuracy |
| worldsense | `worldsense_qa.json` (dict by video id, `task0`, `task1`, ...) | 3,172 | `videos/<video_id>.mp4` | 4 options | overall accuracy |
| videomme | parquet written to `annotations.json` | 900 (duration short; others with `durations=None`) | `data/<videoID>.mp4`, fetched by `videomme_short.py` | 4 options | overall accuracy |

Official question texts are used where they exist (DAVE multimodal question; MMA, AVHBench, AV-ConfuseBench,
PhoStream, StreamingBench, Daily-Omni, WorldSense and Video-MME use the question field as given). `avtrace` is kept in
the registry for completeness; its data are not released.
