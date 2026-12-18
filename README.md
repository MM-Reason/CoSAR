# Coupling-Aware Streaming Audio-Visual Reasoning

Code for **CoSAR** (**Co**upling-aware **S**treaming **A**udio-visual **R**easoner) and for the construction and evaluation of **SAVR-Bench**.

- Benchmark data: [huggingface.co/datasets/MM-Reason/SAVR-Bench](https://huggingface.co/datasets/MM-Reason/SAVR-Bench)
- Code license: Apache-2.0 (see [LICENSE](LICENSE)); benchmark license: CC BY-NC 4.0 (see the dataset card)

## Overview

Streaming audio-visual reasoning asks a model to use the audio, to bind each sound to the visual event that produced it, and to decide when the evidence from both modalities suffices to answer.
CoSAR builds all three abilities on one statistical object, the *audio-visual coupling distribution*: the type-dependent lag between a sound event and its visual source, together with the probability that no visible event explains the sound.
The distribution is estimated from EPIC-KITCHENS-100 action annotations and EPIC-Sounds sound annotations, and it is used in three components.

| Component | Role | Code |
|---|---|---|
| Coupling estimation | EM fit of the lag kernels, the source-compatibility table and the off-screen probability | `coupling_estimation/`, `cosar/coupling/`, `cosar/train/stage0.py` |
| CIGT (Coupling-Intervened Group Training) | edits the audio of real videos into minimal contrast groups in which every unimodal shortcut is at chance level | `cosar/data/cigt_gen.py`, `cosar/train/stage1.py`, `cosar/train/stage2.py` |
| CPA (Coupling-Prior Attention) | adds the log-lag prior and an off-screen slot to deep cross-modal attention heads, so that the attention weights equal the posterior over sound sources | `cosar/models/cpa.py`, `cosar/models/prior.py` |
| CHA (Coupling-Hazard Answering) | answers once the hazard rate of the outstanding evidence falls below a cost-dependent threshold | `cosar/coupling/hazard.py`, `cosar/infer/`, `cosar/train/stage3.py` |

SAVR-Bench is a test benchmark of minimal contrast groups on egocentric kitchen video, with annotated evidence-arrival times and three query timings per item (retrospective, real-time, forward).
The same construction engine (`bench/`) produces the benchmark groups and the CIGT training groups, on a participant-level split of EPIC-KITCHENS-100, so that no test participant, test video or test audio enters training.

The repository covers every experiment of the paper: training on three omni-modal backbones (MiniCPM-o 4.5, Qwen2.5-Omni-7B, Qwen3-Omni-30B-A3B-Instruct), the training and streaming baselines, the evaluation on SAVR-Bench and on eight external benchmarks, the ablations and sweeps, the analyses, the human checks of the benchmark, and numerical checks of the two theorems.
Trained checkpoints are not distributed; the commands below train every model from the public backbone weights.

## Repository layout

```
cosar/                    Python package
  coupling/               lag kernels, coupling table, binding posterior (Theorem 1), hazard and deadline rule (Theorem 2)
  data/                   SAVR-Bench loaders and pools, media decoding and audio mixing, streaming chunks,
                          CIGT group generator, natural instruction data
  models/                 coupling prior, CPA heads with the off-screen slot, CoSAR wrapper, streaming session,
                          backbones/ (MiniCPM-o 4.5, Qwen2.5-Omni and Qwen3-Omni, a CPU stub for tests)
  train/                  stage0 (coupling table), stage1 (SFT with detection and prior losses, and the
                          SyncRA / ACPO / OmniVinci-style baseline objectives), stage2 (group-reward GRPO),
                          stage3 (temperature, a0/a1 calibration, stop and trigger heads)
  infer/                  Algorithm 1 (paused and real clock), CHA and the other answer controllers
  eval/                   SAVR-Bench runner, scoring, metrics, paired bootstrap, lambda selection, efficiency,
                          attention dumps, external benchmark runner and adapters, LLM judge, reasoning split
  baselines/              streaming baselines (VideoLLM-online, Dispider) with audio captions
  analysis/               tables, figures, RQ1 diagnostics, error analysis
configs/                  base.yaml, make_configs.py and the generated configs; MANIFEST.tsv maps each config to a
                          paper table or figure, its training stages and its answer controllers
scripts/                  slurm/ (pipeline, data preparation, backbone checks, external benchmarks, reasoning),
                          launch.py, merge_shards.py, setup/, download/, checks/, h6/ (human reference study)
bench/                    SAVR-Bench construction (steps 2 to 8), natural part, probes, consistency checks,
                          cluster/ (video download and transcoding), h1_review/ and h4_review/ (human checks)
coupling_estimation/      coupling-distribution fit on the EPIC annotations, sensitivity analysis, fitted results,
                          h3_review/ (human check of the matched sources)
artifacts/coupling/       coupling table built from the fits in coupling_estimation/results
tests/                    CPU tests (stub backbone, synthetic media)
```

## Installation

Clone the repository and work from its root:

```bash
git clone https://github.com/MM-Reason/CoSAR.git
cd CoSAR
```

### CPU environment (tests, benchmark construction, analysis)

```bash
conda create -n cosar -c conda-forge python=3.11 numpy scipy pandas pyyaml pytorch pysoundfile matplotlib scikit-learn pytest ffmpeg
conda activate cosar
python -m pytest -q tests
```

The tests run on CPU with the stub backbone and synthetic media.
Tests that need the benchmark release, local video or a development build of the benchmark are skipped when those files are absent.

### GPU environments

MiniCPM-o 4.5 and the two Qwen-Omni models require different `transformers` versions, so they use two environments.
The versions below are the ones used for the paper.

| Environment | Backbones | Python | torch | transformers | peft |
|---|---|---|---|---|---|
| `savr_hf451` | MiniCPM-o 4.5 | 3.12 | 2.14 (CUDA 13.0) | 4.51.3 | 0.15.2 |
| `savrb` | Qwen2.5-Omni-7B, Qwen3-Omni-30B-A3B-Instruct | 3.12 | 2.14 (CUDA 13.0) | 5.22.2 | 0.22.0 |

Both environments additionally need `accelerate`, `av`, `librosa`, `soundfile`, `torchaudio`, `torchvision`, `pyyaml`, `scikit-learn` and `pytest`, and a system `ffmpeg`.
The SLURM scripts expect the environments under `$R/conda_envs/<name>`.
After creating the two environments with the packages above, `scripts/setup/setup_envs.sh` adds the CoSAR dependencies and runs the test suite in each:

```bash
export R=/path/to/fast/local/disk        # holds conda_envs/, checkpoints/, savr/, data/, cosar_runs/
bash scripts/setup/setup_envs.sh
```

The streaming baselines VideoLLM-online and Dispider, and the Qwen2-Audio captioner that gives them the audio as text, get their own environments and repositories:

```bash
bash scripts/setup/setup_streaming_baselines.sh
```

### Backbone weights

```bash
bash scripts/download/download_models.sh   # downloads the three backbones into $R/checkpoints
```

| Backbone | Hugging Face repository | Folder under `$R/checkpoints` |
|---|---|---|
| MiniCPM-o 4.5 | `openbmb/MiniCPM-o-4_5` | `MiniCPM-o-4_5` |
| Qwen2.5-Omni-7B | `Qwen/Qwen2.5-Omni-7B` | `Qwen2.5-Omni-7B` |
| Qwen3-Omni-30B-A3B-Instruct | `Qwen/Qwen3-Omni-30B-A3B-Instruct` | `Qwen3-Omni-30B-A3B-Instruct` |

## Data

### 1. EPIC-KITCHENS-100 and EPIC-Sounds annotations

Download the annotation CSV files from [epic-kitchens-100-annotations](https://github.com/epic-kitchens/epic-kitchens-100-annotations) and [epic-sounds-annotations](https://github.com/epic-kitchens/epic-sounds-annotations) and place them as follows:

```
data/raw/epic100/EPIC_100_train.csv
data/raw/epic100/EPIC_100_validation.csv
data/raw/epic100/EPIC_100_video_info.csv
data/raw/epic100/EPIC_100_verb_classes.csv
data/raw/epic100/EPIC_100_noun_classes.csv
data/raw/epic_sounds/EPIC_Sounds_train.csv
data/raw/epic_sounds/EPIC_Sounds_validation.csv
```

### 2. SAVR-Bench

Download the frozen release into the folder that the code reads, and verify the checksums:

```bash
pip install -U huggingface_hub
hf download MM-Reason/SAVR-Bench --repo-type dataset --local-dir bench/out/v3_full/release
(cd bench/out/v3_full/release && shasum -a 256 -c SHA256SUMS)
```

| File | Pool name in the code | Content |
|---|---|---|
| `savr_test.jsonl` | `test` | full test pool, 2,237 groups, 6,749 members |
| `savr_test_sub.jsonl` | `test_sub` | stratified subset used for the experiment tables, 1,095 groups, 3,401 members |
| `savr_test_natural.jsonl` | `test_natural` | natural part on the original audio, 215 items |
| `savr_dev.jsonl` | `dev` | dev pool for calibration and model selection, 1,145 groups |
| `savr_dev_natural.jsonl` | `dev_natural` | natural part of the dev pool, 96 items |
| `savr_train.jsonl` | `train` | benchmark-format groups on 24 train-pool videos (training itself reads the CIGT groups of step 2 below) |

The participant-level split (`bench/out/partition.json`) and the list of evaluation videos (`bench/out/v3_full/videos_eval.txt`) are part of this repository.
The record format is described on the dataset card.

### 3. Videos

SAVR-Bench stores time stamps, not media: every member is rendered at run time from the EPIC-KITCHENS-100 video and the inserted sound clips, which come from other videos of the same pool.
The code reads a low-resolution copy of each video (640x360, 10 fps, MPEG-4 video, 16 kHz mono AAC).
`bench/cluster/fetch_epic_lowres.sh` downloads each video from the official EPIC-KITCHENS server, transcodes it with these parameters, checks its duration and deletes the original:

```bash
export R=/path/to/fast/local/disk
mkdir -p $R/savr/logs
cd bench/cluster
# evaluation: all test and dev videos plus the train-pool videos of savr_train.jsonl (251 videos, 31.7 h, about 18 GB after transcoding)
bash fetch_epic_lowres.sh fetch_list_eval.txt 3 > $R/savr/logs/fetch_eval.log 2>&1
# training: the remaining train-pool videos (381 videos, 56.2 h, about 33 GB after transcoding)
bash fetch_epic_lowres.sh fetch_list_train.txt 3 > $R/savr/logs/fetch_train.log 2>&1
cd ../..
export COSAR_VIDEO_DIRS=$R/savr/epic_lowres
```

The transcoded files are written to `$R/savr/epic_lowres/<video_id>.mp4`; rerunning a command skips finished videos and resumes partial downloads.
Each line of a fetch list reads `<video_id> <pool> <duration_s> <url> [<url> ...]`.
The download volume is about 11 GB per hour of video, so the evaluation set alone needs about 350 GB of transfer.
Keep the transcoding parameters fixed, since the frame sampling and the audio mixing of the benchmark depend on them.

### 4. External benchmarks (Tables 3 and 4)

```bash
export DATA_ROOT=$R/data
bash scripts/download/download_external.sh all   # dave mmabench avhbench phostream streamingbench_omni dailyomni worldsense videomme
```

Each benchmark is placed under `$R/data/external/<name>`.
`cosar/eval/external/FORMATS.md` lists the files and fields every adapter reads.
Items of DAVE that come from videos of our training pool are excluded automatically.

## Paths and environment variables

All paths have defaults relative to the repository root and can be overridden:

| Variable | Default | Meaning |
|---|---|---|
| `R` | none (required by the SLURM scripts) | fast local disk with `conda_envs/`, `checkpoints/`, `savr/`, `data/`, `cosar_runs/` |
| `REPO` | repository root | copy of this repository on the compute node |
| `COSAR_VIDEO_DIRS` | `data/videos_lowres` (`$R/savr/videos_lowres` inside the SLURM scripts) | colon-separated folders of transcoded videos |
| `COSAR_RAW` | `data/raw` | EPIC annotations |
| `COSAR_BENCH_OUT` | `bench/out/v3_full` | benchmark build folder; the release is read from its `release/` subfolder |
| `COSAR_RUNS` | `runs` (`$R/cosar_runs` inside the SLURM scripts) | run outputs and checkpoints |
| `COSAR_CKPT` | `$R/checkpoints` | backbone weights |
| `COSAR_DATA_ROOT` | `$R/data` | external benchmarks under `external/<name>` |
| `COSAR_FFMPEG` | `ffmpeg` | ffmpeg binary |
| `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL` | none | only for rebuilding the benchmark (paraphrases, text probe, source judge) and for the PhoStream judge; `SAVR_ENV_FILE=<file>` may hold the three values |

`scripts/slurm/common.sh` is sourced by every SLURM script; it sets these variables from `$R` and `$REPO`, enters the repository and selects the conda environment of the backbone named in the config.
The scripts can also run without SLURM (`bash scripts/slurm/pipeline.sbatch` with the same environment variables).
Adapt the `#SBATCH` header lines (partition, time, memory) to your cluster or override them on the `sbatch` command line.
Checkpoints are written to `$COSAR_RUNS/<run>`; predictions, scores and logs are copied to `runs/<run>` at the end of each job.
When `$COSAR_RUNS` is node-local, run all jobs of one backbone on the node that holds its checkpoints, or set `COSAR_RUNS` to a shared folder.

## Quick check on CPU

The stub backbone runs the full evaluation path on the released groups with synthetic media, which checks the installation and the data placement without a GPU or video:

```bash
export PYTHONPATH=$PWD
python -m cosar.eval.savr --config configs/smoke/stub_cosar.yaml --set data.bench_out=bench/out/v3_full \
  --pool test_sub --controller cha --limit 12 --out runs/stub/eval/test_sub/cha.jsonl
python -m cosar.eval.score runs/stub/eval/test_sub/cha.jsonl --boot 100 --out runs/stub/eval/test_sub/cha_score.json
```

## Experiment workflow

All commands run from the repository root with `R`, `COSAR_VIDEO_DIRS` and, if needed, `COSAR_RUNS` exported.
Create the log folder once with `mkdir -p runs/logs`.
The order below follows the dependencies between the steps.

### Step 1. Coupling distribution (Fig. 2)

`coupling_estimation/fit_coupling.py` fits the coupling distribution on the EPIC annotations by EM; it runs on CPU in about 25 minutes.

```bash
cd coupling_estimation
python fit_coupling.py cv            # 5-fold cross-validation over the number of kernels M = 2..6
python fit_coupling.py fit 6         # sound-anchored fit with M = 6, circular-shift controls
python fit_coupling.py boot 6 100    # 100 bootstrap resamples for the per-class intervals
python fit_coupling.py visual 6      # visual-anchored direction
python outputs.py                    # per-class table, fitted densities and hazard curves (results/figure_data/)
python sensitivity.py                # robustness to the number of kernels, the semantic term and the class-size threshold
cd ..
```

The fitted results used in the paper are included in `coupling_estimation/results/`.
Construction and training use `fit_sound_heldout.pkl`, which `bench/step6_partition.py` refits on the train-pool videos only; `cosar.coupling.table.load_table` refuses the table of `fit_sound.pkl`, which was fitted on all annotated videos and serves only Fig. 2.

### Step 2. SAVR-Bench construction (optional)

The released benchmark can be used as it is.
To rebuild it, run the construction steps on the videos listed in `bench/out/v3_full/videos_eval.txt` (the steps read only annotations and video ids; the videos are needed for the omni-model probes and for viewing):

```bash
python bench/step6_partition.py                      # participant-level split and held-out sound classes -> bench/out/partition.json
bash bench/run_v3_full.sh                            # steps 2, 5, 6 (--apply), 3, 4, 7 on bench/out/v3_full
python bench/step8_subset.py --dir bench/out/v3_full # stratified test subset (pool test_sub)
```

| Step | Script | Output |
|---|---|---|
| 2 | `bench/step2_groups.py` (all families), `bench/engine.py`, `bench/step2_groups_f1.py` | minimal contrast groups with lags drawn from the coupling distribution |
| 2n | `bench/step2_natural.py`, `bench/check_natural.py` | natural part (F1, F3) on the original audio |
| 3 | `bench/step3_paraphrase.py` | paraphrases with a back-check (needs an OpenAI-compatible endpoint) |
| 4 | `bench/step4_probes.py`; `scripts/probe_savr.sbatch` | position, text, audio-only and frames-only probes; groups solved by a single cue are removed |
| 5 | `bench/step5_query_times.py` | evidence time and the three query times per group |
| 6 | `bench/step6_partition.py --apply` | checks of the split on the built groups |
| 7 | `bench/step7_release.py` | release files, statistics, figure data |
| 8 | `bench/step8_subset.py` | `savr_test_sub.jsonl` |

The omni-model probes of step 4 run on GPU with the zero-shot MiniCPM-o 4.5:

```bash
sbatch --array=0-8 --output=runs/logs/%x-%A_%a.out \
  --export=ALL,MODEL=minicpmo45,SET="data.bench_out=bench/out/v3_full",TAG=v3_full scripts/probe_savr.sbatch
python bench/step4_probes.py --dir bench/out/v3_full --omni runs/probes/v3_full/minicpmo45
python bench/step7_release.py --dir bench/out/v3_full
```

The human checks of the benchmark are reproducible with the pages and scoring scripts in `bench/h1_review/` (labels, evidence times and paraphrases), `bench/h4_review/` (realism of inserted sounds) and `coupling_estimation/h3_review/` (matched sound sources); the judgement files of the released benchmark are included.

### Step 3. Stage 0 and CIGT training groups (CPU)

`scripts/slurm/prep_cpu.sbatch` builds the coupling table with the visual direction refitted on the train pool (`artifacts/coupling/khat.npz`), the tables with M = 2..6 for the CPA ablation, and four sets of CIGT training groups, each followed by step 5 for the query times:

| Variant | Used by |
|---|---|
| `artifacts/cigt/khat_c1` | all main runs |
| `artifacts/cigt/khat_c0`, `artifacts/cigt/uniform_c0` | CIGT ablation |
| `artifacts/cigt/khat_c1_cap16` | group-count sweep |

```bash
sbatch --output=runs/logs/prep-%j.out scripts/slurm/prep_cpu.sbatch
for v in khat_c1 khat_c0 uniform_c0 khat_c1_cap16; do python bench/check_train_groups.py artifacts/cigt/$v; done
```

`check_train_groups.py` must report zero held-out sound classes and zero test or dev videos for every variant.

### Step 4. Backbone check and CPA head ranking (GPU, once per backbone)

```bash
for m in minicpmo45 qwen25omni7b qwen3omni30b; do
  sbatch --output=runs/logs/%x-%j.out --export=ALL,MODEL=$m scripts/slurm/gpu_checks.sbatch
done
```

This checks the streaming wrapper and the CPA path, and ranks the attention heads of the zero-shot backbone on dev by audio-visual attention mass (`artifacts/heads/<model>.json`), from which CPA takes 4 heads in each of 4 deep layers.

### Step 5. Training and evaluation of one configuration

`scripts/slurm/pipeline.sbatch` runs one configuration end to end: the training stages, the evaluation with each answer controller, a muted run for the audio-reliance index, scoring with bootstrap intervals, and, with `ANALYSIS=1`, the attention dump and the efficiency measurement.
The main CoSAR run on MiniCPM-o 4.5:

```bash
sbatch --nodelist=<node> --output=runs/logs/%x-%j.out \
  --export=ALL,CONFIG=configs/main/minicpmo45_cosar.yaml,STAGES=1:2:3,CONTROLLERS="cha;immediate;oracle",POOLS="test_sub test_natural dev",MUTE_TIMINGS=retrospective,ANALYSIS=1 \
  scripts/slurm/pipeline.sbatch
```

| Variable | Meaning |
|---|---|
| `CONFIG` | config file; the run name is its file stem |
| `STAGES` | `1:2:3` for CoSAR, `1:3` for the training baselines, `3` for the StreamReady-style trigger head, unset for zero-shot and evaluation-only rows |
| `CONTROLLERS` | answer controllers to evaluate (column 5 of `configs/MANIFEST.tsv`, plus `oracle`) |
| `POOLS` | `test_sub test_natural` for the tables; add `dev` where a choice is made on dev |
| `EVAL_FROM=<run>` | evaluate the checkpoint and calibration of another run (CHA ablation, lambda sweep, factorial rows with CHA) |
| `SELECTED_LAMBDA=1` | evaluate with the lambda chosen on dev (`stage3/calib_selected.json`) |
| `MUTE=0`, `MUTE_TIMINGS=retrospective` | skip the muted run, or restrict it to retrospective queries (the MuteGap of the main table) |
| `REAL=1` | also evaluate the first controller under the real clock |
| `EVAL=0` | train only |
| `EVAL_ARGS="--gshard 0 --ngshards 2"` | evaluate every second group (whole groups), used for the sweep points |
| `NSHARDS=<n>`, `SHARD=<i>` | split the rows of each pool over jobs; afterwards `python scripts/merge_shards.py runs/<run>` concatenates and scores them |
| `EXTRA="key=value ..."` | config overrides, e.g. `EXTRA="seed=1"` |

`scripts/launch.py` prints the submission lines for every row of the manifest, with all runs of one backbone pinned to one node:

```bash
python scripts/launch.py --tables tab:main --pools "test_sub test_natural dev" \
  --node_minicpmo45 <node1> --node_qwen25omni7b <node2> --node_qwen3omni30b <node3> > runs/submit.sh
bash runs/submit.sh
```

Rows with `EVAL_FROM` read the checkpoint of another run and must be submitted after that run has finished.
Training hyperparameters are in `configs/base.yaml` and the generated configs (`configs/make_configs.py`); every method on one backbone shares the same budget.
Training Qwen3-Omni-30B-A3B needs a GPU with more than 80 GB of memory; the other two backbones train on one 80 GB GPU.

### Step 6. Lambda selection on dev

The CHA cost lambda is chosen on dev and the main run is evaluated again with the selected value:

```bash
python scripts/launch.py --tables "fig:frontier + lambda selection" --node_minicpmo45 <node1> > runs/submit_lambda.sh   # runs lam<value>, on dev and the test pools
bash runs/submit_lambda.sh
python -m cosar.eval.select_lambda --preds runs/lam*/eval/dev/cha.jsonl \
  --calib $COSAR_RUNS/minicpmo45_cosar/stage3/calib.json --out $COSAR_RUNS/minicpmo45_cosar/stage3/calib_selected.json
sbatch --nodelist=<node1> --output=runs/logs/%x-%j.out \
  --export=ALL,CONFIG=configs/main/minicpmo45_cosar.yaml,SELECTED_LAMBDA=1,CONTROLLERS="cha",POOLS="test_sub test_natural" \
  scripts/slurm/pipeline.sbatch
```

The lambda that maximizes TWAq on dev is selected (ties: lower PR).
Qwen3-Omni-30B-A3B has its own sweep under `configs/sweeps/lambda_qwen3omni30b/`.

### Step 7. Baselines

| Baseline | Configs | Stages |
|---|---|---|
| Zero-shot backbone | `configs/main/<backbone>_zeroshot.yaml` | evaluation only |
| Answer SFT on the same data | `configs/main/<backbone>_answer_sft.yaml` | 1, 3 |
| SyncRA-style, ACPO-style, OmniVinci-style objectives | `configs/main/<backbone>_{syncra,acpo,omnivinci}.yaml` | 1, 3 |
| StreamReady-style trigger head | `configs/main/<backbone>_streamready.yaml` | 3 |
| VideoLLM-online, Dispider | `cosar/baselines/streaming_external/` | evaluation only |

They are submitted with step 5 (`launch.py --tables tab:main`).
The two streaming models run in their own environments on exported clips, with the audio given as captions:

```bash
python -m cosar.baselines.streaming_external.savr_io export --config configs/main/minicpmo45_zeroshot.yaml \
  --pool test_sub --clips $R/savr/clips_test_sub --out runs/streaming/requests_test_sub.jsonl
sbatch --export=ALL,BASELINE=videollm_online,REQ=runs/streaming/requests_test_sub.jsonl,OUT=runs/streaming/videollm_online_test_sub.jsonl \
  scripts/slurm/run_streaming_external.sbatch
sbatch --export=ALL,BASELINE=dispider,REQ=runs/streaming/requests_test_sub.jsonl,OUT=runs/streaming/dispider_test_sub.jsonl \
  scripts/slurm/run_streaming_external.sbatch
python -m cosar.baselines.streaming_external.savr_io merge --help   # merges the answers into runs/<baseline>/eval/test_sub/native.jsonl
```

### Step 8. External benchmarks (Tables 3 and 4)

```bash
for c in zeroshot acpo cosar; do
  sbatch --nodelist=<node> --output=runs/logs/%x-%j.out \
    --export=ALL,CONFIG=configs/main/minicpmo45_$c.yaml,SELECTED_LAMBDA=$([ $c = cosar ] && echo 1 || echo 0) scripts/slurm/ext.sbatch
done
python -m cosar.eval.judge $COSAR_RUNS/minicpmo45_cosar/ext/phostream.jsonl   # LLM judge for the open-ended PhoStream answers
python -m cosar.analysis.ext_table --runs minicpmo45_zeroshot minicpmo45_acpo minicpmo45_cosar \
  --pairs minicpmo45_cosar:minicpmo45_zeroshot --boot 1000
```

`BENCHMARKS="dave avhbench"` restricts the benchmarks, `MUTE=1` writes the muted predictions used for the audio-necessity rate, and `CONTROLLER=<tag>` sets the answer controller of the streaming items.

### Step 9. Ablations and sweeps

All ablation and sweep configs are listed in `configs/MANIFEST.tsv` and are submitted like the main runs:

```bash
python scripts/launch.py --tables tab:abl_cigt,tab:abl_cpa,tab:abl_cha,tab:factorial,fig:rq_audio,tab:transfer \
  --pools "test_sub test_natural" --node_minicpmo45 <node1> > runs/submit_ablations.sh
bash runs/submit_ablations.sh
```

| Paper item | Configs |
|---|---|
| CIGT ablation (Table 5), sensitivity (Fig. 10a) | `configs/ablations/cigt/*`: natural data only, uniform lags, coupling lags, padding (C1), group mode (C2), group reward, K = 2..4, omega sweep |
| CPA ablation (Table 6), sensitivity (Fig. 10b) | `configs/ablations/cpa/*`: no prior, Gaussian, symmetric learned, type-agnostic, full, no off-screen slot, no prior loss, random initialization, layer choice, L_b and H_b sweeps, M = 2..6 |
| CHA ablation (Table 7), frontier (Fig. 9) | `configs/ablations/cha/*` (evaluation of the main run with each controller) and `configs/sweeps/lambda/*` |
| Factorial design (Table 8) | `configs/ablations/factorial/cigt{0,1}_cpa{0,1}_cha{0,1}.yaml` |
| Audio-necessity sweep (Fig. 13b) | `configs/sweeps/rho/*` |
| Group-count scaling (Table 9) | `configs/sweeps/ngroups/*` |

### Step 10. Tables, figures and analyses

Scoring of a prediction file and paired differences between two runs (bootstrap over groups):

```bash
python -m cosar.eval.score runs/minicpmo45_cosar/eval/test_sub/cha.jsonl --mute runs/minicpmo45_cosar/eval/test_sub/cha__mute.jsonl \
  --boot 1000 --out runs/minicpmo45_cosar/eval/test_sub/cha_score.json
python -m cosar.eval.paired runs/minicpmo45_cosar/eval/test_sub/cha.jsonl runs/minicpmo45_acpo/eval/test_sub/immediate.jsonl
python -m cosar.eval.paired A.jsonl B.jsonl --strata         # binding gains by number of candidates, |lag| quartile and lag sign
python -m cosar.eval.paired A.jsonl B.jsonl --where timing=forward
```

Paper tables and figures (outputs in `runs/analysis/`):

```bash
python -m cosar.analysis.tables  --pool test_sub --natural-pool test_natural --boot 1000
python -m cosar.analysis.figures --pool test_sub --thresholds runs/analysis/thresholds.json
python -m cosar.analysis.rq1     --pool test_sub
python -m cosar.analysis.errors  --pool test_sub
```

The thresholds file holds `{"kappa": ..., "gamma": ...}`, the interval of the audio-necessity rate shaded in Fig. 13b.
`cosar/analysis/NOTES.md` describes the inputs and outputs of each analysis script.

Additional experiments of the appendix:

```bash
# explicit reasoning with and without CPA, at the oracle answer time
sbatch --nodelist=<node> --export=ALL,CONFIG=configs/main/minicpmo45_cosar.yaml scripts/slurm/reason.sbatch
sbatch --nodelist=<node> --export=ALL,CONFIG=configs/ablations/factorial/cigt1_cpa0_cha0.yaml scripts/slurm/reason.sbatch
python -m cosar.eval.reason_split $COSAR_RUNS/minicpmo45_cosar/eval/test_sub/oracle_reason256.jsonl
# full test pool instead of the subset
sbatch --nodelist=<node> --export=ALL,CONFIG=configs/main/minicpmo45_cosar.yaml,SELECTED_LAMBDA=1,CONTROLLERS="cha",POOLS="test" scripts/slurm/pipeline.sbatch
# efficiency under the real clock
python -m cosar.eval.efficiency --config configs/main/minicpmo45_cosar.yaml --ckpt $COSAR_RUNS/minicpmo45_cosar/stage3/ckpt \
  --calib $COSAR_RUNS/minicpmo45_cosar/stage3/calib_selected.json --pool test_sub --out runs/minicpmo45_cosar/efficiency.json
```

The human reference study under the real-clock protocol uses `scripts/h6/`: `make_h6.py` samples the items and renders the clips the models receive, `serve_h6.py` serves the participant page locally, and `score_h6.py` scores humans and models on the same rows.

## Paper results and commands

| Paper item | Configs or inputs | Command |
|---|---|---|
| Fig. 2, coupling distribution | EPIC annotations | Step 1 |
| SAVR-Bench statistics (Fig. 8, Table 14) | release | `bench/step7_release.py`, `bench/step8_subset.py` |
| Table 2, main results; Table 17, full results | `configs/main/*` (21 configs), streaming baselines | Steps 5 to 7, `cosar.analysis.tables --tables main` |
| Table 3 and Table 4, external benchmarks; Table 20 | main zero-shot, best baseline and CoSAR runs | Step 8, `cosar.analysis.ext_table` |
| Fig. 9, accuracy-latency frontiers | CHA ablation, lambda sweep | Step 9, `cosar.analysis.figures --figures frontier` |
| Fig. 10, sensitivity | CIGT and CPA sweeps | Step 9, `cosar.analysis.figures --figures sensitivity` |
| Tables 5 to 8, ablations and factorial design | `configs/ablations/*` | Step 9, `cosar.analysis.tables --tables abl_cigt,abl_cpa,abl_cha,factorial` |
| Fig. 11 and Fig. 12, RQ1 diagnostics | zero-shot runs, muted runs, attention dumps | `cosar.analysis.rq1` |
| Fig. 13, audio reliance (RQ2) | attention dumps, `configs/sweeps/rho/*` | `cosar.analysis.figures --figures rq_audio` |
| Fig. 14, learned prior and binding gains (RQ3); Tables 18 and 19, Fig. 17 | main CoSAR run, CPA ablation | `cosar.analysis.figures --figures rq_binding`, `cosar.eval.paired --strata` |
| Fig. 15, answer timing (RQ4) | main CoSAR run evaluated with `--trace` | `cosar.analysis.figures --figures timing` |
| Table 9, transfer and scaling (RQ5) | natural pool, held-out classes, `configs/sweeps/ngroups/*`, three backbones | `cosar.analysis.tables --tables transfer` |
| Table 10, efficiency (RQ6) | main zero-shot and CoSAR runs | `ANALYSIS=1` in Step 5, `cosar.eval.efficiency` |
| Fig. 16 and Table 22, failure modes (RQ7) | all runs with predictions | `cosar.analysis.errors` |
| Table 15, human reference | `scripts/h6/` | `make_h6.py`, `serve_h6.py`, `score_h6.py` |
| Table 21, explicit reasoning | main CoSAR run, factorial row without CPA | `scripts/slurm/reason.sbatch`, `cosar.eval.reason_split` |
| Theorems 1 and 2, Corollaries 1 and 2 | | `tests/test_theorem1.py`, `tests/test_theorem2.py` |

## Evaluation protocol

- Streaming input: 0.5 s chunks, 2 frames per second, 60 s of history before the query; the stream ends 20 s after the later of the query time and the evidence time.
- Clock: the paused clock (the video waits while the model computes) is the default, so results do not depend on the hardware; `--clock real` replays the stream in real time and records dropped chunks.
- Each benchmark group has K members that share the video and the question and differ in one audio intervention; each member is asked at three query times.

| Controller tag | Answer time |
|---|---|
| `immediate` | at the query time |
| `oracle` | at the later of the query time and the evidence time (reference only) |
| `fixed1`, `fixed2`, `fixed4`, `fixed8` | a fixed delay after the query |
| `conf` | when the answer confidence exceeds 0.8 |
| `trigger` | learned trigger head (StreamReady-style) |
| `hazard_agnostic`, `hazard_typed` | hazard rule without type, or without the off-screen posterior |
| `cha` (`hazard_typed_offscreen`) | full CHA rule |
| `distilled`, `rule_distilled` | stop head distilled from the CHA rule, alone or combined with it |

| Metric | Definition |
|---|---|
| Acc | accuracy over (member, query time) rows |
| GAcc | a (group, query time) counts as correct only if every member is answered correctly |
| ARI | audio-reliance index: mean fraction of member pairs of a group with different predicted answers |
| MuteGap | Acc minus the accuracy of the same rows with the audio muted |
| BAcc | accuracy on binding items with a visible source, also reported by number of candidate actions, \|lag\| quartile and lag sign |
| Off-F1, Off-ECE | F1 and calibration error of the "no visible source" decision |
| PR | premature-response rate, the share of answers given before the evidence time |
| TWA, TWAq | timeliness-weighted accuracy with a 3 s decay after the evidence time (TWAq counts the delay from the later of the query and evidence times) |
| AULC | area under the accuracy-latency envelope of a set of controllers, up to 30 s |

Every score file reports these metrics overall, per query timing and for held-out versus seen sound classes, with 95% bootstrap intervals over groups.

## Output layout

```
runs/<run>/stage{1,2,3}/                         training logs and calibration (checkpoints stay in $COSAR_RUNS/<run>)
runs/<run>/eval/<pool>/<tag>.jsonl               one row per member and query time: prediction, answer time, probabilities
runs/<run>/eval/<pool>/<tag>__mute.jsonl         muted run;  __real: real clock;  __blank: frames replaced by black
runs/<run>/eval/<pool>/<tag>_score.json          metrics with bootstrap intervals
runs/<run>/ext/<benchmark>.jsonl                 external benchmark predictions
runs/<run>/attn/<pool>.npz, efficiency.json      attention dumps and speed
runs/analysis/{tables,figures}/                  paper tables (csv, tex) and figures (pdf)
```

## License

The code is released under the Apache License 2.0.
SAVR-Bench is released under CC BY-NC 4.0, following the licenses of EPIC-KITCHENS-100 and EPIC-Sounds, from whose annotations it is derived; the videos are distributed by the EPIC-KITCHENS project under its own terms.
The backbone models and the baselines are subject to the licenses of their respective releases.

## Acknowledgements

SAVR-Bench and the training groups are built on [EPIC-KITCHENS-100](https://epic-kitchens.github.io/) and [EPIC-Sounds](https://epic-kitchens.github.io/epic-sounds/).
The backbones are [MiniCPM-o 4.5](https://huggingface.co/openbmb/MiniCPM-o-4_5), [Qwen2.5-Omni-7B](https://huggingface.co/Qwen/Qwen2.5-Omni-7B) and [Qwen3-Omni-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct); the streaming baselines are [VideoLLM-online](https://github.com/showlab/videollm-online) and [Dispider](https://github.com/Mark12Ding/Dispider).
