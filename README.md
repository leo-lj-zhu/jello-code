# JELLO: Learning to Loop Diffusion Transformers for Reward Alignment

<p align="center">
  <em>Jointly Evolving Loops via Lamarckian Optimization</em>
</p>

<p align="center">
  <a href="https://leo-lj-zhu.github.io/"><strong>Leo Zhu</strong></a> &nbsp;&middot;&nbsp;
  <a href="https://abhinavsh.info/"><strong>Abhinav Shrivastava</strong></a> &nbsp;&middot;&nbsp;
  <a href="https://www.aniaggarwal.com/"><strong>Anirud Aggarwal</strong></a>
</p>

<p align="center">
  <a href="https://leo-lj-zhu.github.io/jello/"><img src="https://img.shields.io/badge/Project-Website-2563eb.svg" alt="Project Website"></a>
  <a href="https://huggingface.co/JELLO-Loop-DiTs"><img src="https://img.shields.io/badge/Checkpoints-Hugging%20Face-f59e0b.svg" alt="Hugging Face Checkpoints"></a>
  <!-- Update arXiv link once published -->
  <a href="#"><img src="https://img.shields.io/badge/Paper-arXiv%20(coming%20soon)-b31b1b.svg" alt="arXiv"></a>
</p>

## Overview

Many of the biggest advances in generative modeling have come from spending more computation at inference time. Diffusion transformers (DiTs) do this by denoising iteratively, passing the image through a stack of transformer blocks at every step, yet within each step they run every block only once. Looping blocks adds depth without adding parameters, but DiTs have so far been looped only with hand-crafted schedules or by training from scratch.

We introduce **JELLO (Jointly Evolving Loops via Lamarckian Optimization)**, which learns loop schedules for a pretrained DiT with evolutionary search while training lightweight adapters, and passes each candidate's adapted weights on to its offspring. We use it to align DiTs with human preference proxies:

- **Better quality at lower compute.** On Scale-RAE DiT-9.8B, JELLO beats Loop Guidance on DPG-Bench (83.85 vs. 82.55) with 75% less compute. On four of five backbones, it outscores every test-time scaling (TTS) sampler on DPG-Bench with 4–5× less compute.
- **More than extra steps or adapters alone.** On MiniT2I, JELLO lifts DPG-Bench from 82.21 to 84.28 and HPSv3 from 8.45 to 10.59 against a no-loop baseline with slightly more compute, and beats the same adapters trained without loops on all five backbones.
- **Combines with reward fine-tuning and TTS.** EAM + JELLO beats EAM on DPG-Bench, HPSv3, and PickScore on all five backbones at equal or fewer block calls, and swapping the no-loop model for JELLO improves DPG-Bench and PickScore for every TTS sampler on all five backbones.
- **Zero-shot transfer from images to video.** PixelUMM's schedule and adapters are learned on images only and transfer to video with no further training, raising overall VBench from 81.92 to 82.29 over a 32-step no-loop baseline that uses slightly more compute.

At inference time, JELLO runs a single forward pass with the learned schedule and merged adapters—no reward model, search, or reranking. See the [project website](https://leo-lj-zhu.github.io/jello/) for interactive qualitative comparisons, Pareto frontiers, and learned loop schedules.

---

## Checkpoints & Inference

Each backbone's learned **loop schedule** (`schedule.json`), **loop gates** (`state.json`), and **config** (`config.yaml`) are checked into [`checkpoints/`](checkpoints/README.md). The trained **NoRA adapter weights and frozen SVD bases** (`learned_states/`) are hosted on Hugging Face under [**`JELLO-Loop-DiTs`**](https://huggingface.co/JELLO-Loop-DiTs):

| Backbone | Checkpoint Name | Steps / Block Calls | Hugging Face Weights | Base Model Setup |
| --- | --- | :---: | --- | --- |
| MiniT2I B/16 | `minit2i` | 20 / 361 | [`JELLO-Loop-DiTs/jello-minit2i-b16`](https://huggingface.co/JELLO-Loop-DiTs/jello-minit2i-b16) | Auto-downloads (`--group minit2i`) |
| MiniT2I B/16 MeanFlow | `minit2i_mf` | 3 / 57 | [`JELLO-Loop-DiTs/jello-minit2i-meanflow`](https://huggingface.co/JELLO-Loop-DiTs/jello-minit2i-meanflow) | Convert JAX weights ([see Setup](#setup)) |
| RAEv2 SigLIP2-B | `raev2` | 8 / 291 | [`JELLO-Loop-DiTs/jello-raev2-siglip2-b`](https://huggingface.co/JELLO-Loop-DiTs/jello-raev2-siglip2-b) | Clone `diffusion-bench/` ([see Setup](#setup)) |
| Scale-RAE DiT-2.4B | `scale_rae_2_4b` | 11 / 468 | [`JELLO-Loop-DiTs/jello-scale-rae-dit-2.4b`](https://huggingface.co/JELLO-Loop-DiTs/jello-scale-rae-dit-2.4b) | Clone `Scale-RAE/` ([see Setup](#setup)) |
| Scale-RAE DiT-9.8B | `scale_rae_9_8b` | 11 / 452 | [`JELLO-Loop-DiTs/jello-scale-rae-dit-9.8b`](https://huggingface.co/JELLO-Loop-DiTs/jello-scale-rae-dit-9.8b) | Clone `Scale-RAE/` ([see Setup](#setup)) |
| PixelUMM (512 px) | `pixelumm` | 28 / 1124 | [`JELLO-Loop-DiTs/jello-pixelumm`](https://huggingface.co/JELLO-Loop-DiTs/jello-pixelumm) | Clone `PixelUMM/` + weights ([see Setup](#setup)) |

### Quickstart (MiniT2I B/16)

MiniT2I is the fastest model to try first because its base model auto-downloads from Hugging Face with no external repo clone:

```bash
# 1. Install the MiniT2I environment
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python --group minit2i
uv pip install --python .venv/bin/python --no-deps -e .
source .venv/bin/activate

# 2. Download the JELLO weights + NoRA basis into checkpoints/minit2i/
python scripts/download_checkpoints.py minit2i
# Equivalent hf CLI command:
#   hf download JELLO-Loop-DiTs/jello-minit2i-b16 --include "learned_states/*" --local-dir checkpoints/minit2i

# 3. Generate an image (or pass --plan to verify files on CPU without loading models)
python scripts/infer.py \
  --checkpoint minit2i \
  --prompt "a red bicycle leaning against a stone wall" \
  --seed 0 \
  --output runs/samples/minit2i.png
```

> **Shortcut**: Passing `--download` to `scripts/infer.py` (e.g., `python scripts/infer.py --checkpoint minit2i --download --prompt "..."`) fetches missing `learned_states/` from Hugging Face automatically. Download all six checkpoints at once with `python scripts/download_checkpoints.py --all`, or check what is installed locally with `python scripts/download_checkpoints.py --list`.

### More Inference Options

```bash
# Scale-RAE with Loop Guidance (reuses the main scale_rae_2_4b weights)
python scripts/infer.py \
  --checkpoint scale_rae_2_4b --variant loop_guidance --download \
  --prompt "a red bicycle leaning against a stone wall" \
  --output runs/samples/scale_rae_lg.png

# Generate from a standalone Hugging Face download directory anywhere on disk
hf download JELLO-Loop-DiTs/jello-raev2-siglip2-b --local-dir /path/to/jello-raev2
python scripts/infer.py \
  --config configs/train/raev2.yaml \
  --schedule /path/to/jello-raev2/schedule.json \
  --state /path/to/jello-raev2/state.json \
  --prompt "a red bicycle leaning against a stone wall" \
  --output runs/samples/raev2.png

# Generate from your own finished scripts/train.py run (picks the best frontier candidate)
python scripts/infer.py \
  --run-dir runs/raev2 \
  --prompt-file prompts/DrawBench200.txt --max-prompts 5 \
  --seeds 0 1 --output-dir runs/samples/raev2_custom

# Compare directly against the frozen no-loop baseline on the same prompt & seed
python scripts/infer.py \
  --config configs/train/minit2i.yaml --no-loop --steps 20 \
  --prompt "a red bicycle leaning against a stone wall" \
  --seed 0 --output runs/samples/minit2i_noloop.png
```

Or call the Python API directly:

```python
from jello import JelloInference

pipe = JelloInference.from_checkpoint("minit2i", device="cuda")
pipe.download()  # downloads learned_states/ from JELLO-Loop-DiTs if not already present
images = pipe.generate(["a red bicycle leaning against a stone wall"], seeds=[0])
images[0][0].save("out.png")
```

See [`checkpoints/README.md`](checkpoints/README.md) for variant details (Loop Guidance and EAM + JELLO curriculum schedules) and directory layout.

---

## Training with JELLO

JELLO uses NSGA-II to learn where, when, and how often to loop transformer blocks while adapting pretrained weights to the resulting schedules. In each generation, parents are selected by Pareto rank for crossover and mutation; each child inherits its parent's NoRA adapters (Lamarckian evolution), trains them for a few steps against ImageReward on its own schedule, and is scored on HPSv3 and block calls to update the Pareto front.

Every backbone has a ready-to-run config under [`configs/train/`](configs/train/) with our exact hyperparameters:

```bash
# Train JELLO on RAEv2 SigLIP2-B (uses all visible GPUs by default; pass --devices to restrict)
python scripts/train.py --config configs/train/raev2.yaml --output-dir runs/raev2

# Dry-run any config without loading models or GPUs
python scripts/train.py --config configs/train/raev2.yaml --output-dir runs/check --dry-run

# Fast CPU smoke test (synthetic reward, no GPU or weights required)
python scripts/train.py --config configs/train/smoke.yaml --output-dir runs/smoke
```

### Backbone Hyperparameters (`configs/train/*.yaml`)

| Backbone | Config | Space / Res | Blocks $B$ | Steps $T$ | Block-call cap | Pop / Gens | $\epsilon$ | Inner LR | Carry AdamW | Notes |
| --- | --- | --- | ---: | --- | ---: | --- | ---: | ---: | :---: | --- |
| Scale-RAE DiT-2.4B | [`scale_rae_2_4b.yaml`](configs/train/scale_rae_2_4b.yaml) | RAE / 224 px | 32 | 9–44 (`K`=10–45) | 1600 | 64 / 50 | 16 | $5\times 10^{-5}$ | yes | AdaLN offsets on |
| Scale-RAE DiT-9.8B | [`scale_rae_9_8b.yaml`](configs/train/scale_rae_9_8b.yaml) | RAE / 224 px | 32 | 9–44 (`K`=10–45) | 1600 | 32 / 50 | 16 | $5\times 10^{-5}$ | yes | AdaLN offsets on, 40/20 split |
| RAEv2 SigLIP2-B | [`raev2.yaml`](configs/train/raev2.yaml) | RAE / 256 px | 30 | 8–32 | 960 | 64 / 50 | 15 | $10^{-4}$ | yes | Encoder/head stage split |
| MiniT2I B/16 | [`minit2i.yaml`](configs/train/minit2i.yaml) | Pixel / 512 px | 17 | 20–90 | 1700 | 64 / 50 | 8.5 | $10^{-4}$ | yes | 16 px HPSv3 shift crop |
| MiniT2I B/16 MeanFlow | [`minit2i_mf.yaml`](configs/train/minit2i_mf.yaml) | Pixel / 512 px | 17 | 2–8 | 136 | 64 / 50 | 1.0 | $10^{-4}$ | no | Distilled MeanFlow student |
| PixelUMM | [`pixelumm.yaml`](configs/train/pixelumm.yaml) | Pixel / 256 px | 36 | 8–32 | 1152 | 64 / 50 | 18 | $5\times 10^{-5}$ | no | Eval at 512 px & T2V transfer |
| HiDream-O1 (bf16 / FP8) | [`hidream_o1.yaml`](configs/train/hidream_o1.yaml) / [`hidream_o1_fp8.yaml`](configs/train/hidream_o1_fp8.yaml) | Pixel / 512 px | 36 | 8–32 | 1152 | 64 / 50 | 18 | $5\times 10^{-5}$ | yes | UniPC shift 3, CFG 5; FP8 adds 32 px shift crop |

All searches place NoRA adapters on every attention and MLP projection (outer rank 192, inner rank 4 / 48 inner dim), run 4 AdamW updates × 4 images per child with ImageReward as the adaptation reward, and score candidates with HPSv3 as the selection reward.

---

## Repository Layout

```text
├── checkpoints/            # Released schedules, gates, and configs (HF learned_states/ download here)
├── configs/
│   ├── train/              # JELLO training configs per backbone (+ inheritance ablations & CPU smoke)
│   ├── baselines/
│   │   ├── adapters_only/  # No-loop adapters-only control configs
│   │   ├── eam/            # Efficient Adjoint Matching (EAM) baseline configs
│   │   └── tts/            # Test-time scaling configs (BoN, PSP, GLASS + FKS)
│   └── video/              # PixelUMM zero-shot text-to-video transfer config
├── scripts/                # Entry points
│   ├── download_checkpoints.py  # Download JELLO weights & NoRA bases from JELLO-Loop-DiTs on HF
│   ├── infer.py            # Unified inference CLI (checkpoints, training runs, or custom weights)
│   ├── train.py            # Run JELLO evolutionary search (or CPU smoke test)
│   ├── train_minit2i_stage2.py
│   ├── ablation_adapters_only.py
│   ├── baseline_eam.py
│   ├── baseline_tts.py
│   ├── eval_frontier.py / eval_frontier_hpsv3.py
│   ├── eval_compositional.py / eval_geneval2.py
│   ├── video_prepare_prompts.py / video_generate.py / video_score.py
│   └── prepare_hpdv3_prompts.py / prepare_minit2i_mf_weights.py
├── jello/                  # Core Python library
│   ├── inference.py        # High-level JelloInference API & HF download helper
│   ├── config.py           # YAML loader with `base:` inheritance + `devices: auto`
│   ├── genome/             # Loop schedules, damping, and backbone block topologies
│   ├── models/             # Scale-RAE, RAEv2, MiniT2I (+ MF), PixelUMM (+ video), HiDream-O1 (+ FP8)
│   ├── adapters/           # NoRA / LoRA / PiSSA / TaRA + EAM
│   ├── search/             # Lamarckian NSGA-II engine, evaluator, multi-GPU worker pool, seeds
│   ├── rewards/            # ImageReward, HPSv3, PickScore, Soft-TIFA, DynEval
│   ├── tts/                # Test-time scaling samplers & steering
│   └── eval/               # Frontier candidate loaders & DPG repacking
├── prompts/                # Canonical prompt files (ImageRewardPrompts, DrawBench200, GenEval/2, DPG)
└── tests/                  # Fast CPU-only pytest suite (no GPU or weights required)
```

Run commands from the repository root (the directory containing `pyproject.toml`). Outputs default to `runs/`.

---

## Setup

Install [`uv`](https://docs.astral.sh/uv/getting-started/installation/) and Git.

### CPU Smoke & Tests (No GPU Needed)

```bash
uv venv --python 3.10 .venv-dev
uv pip install --python .venv-dev/bin/python --group dev -e . --no-deps
.venv-dev/bin/python -m pytest -q
.venv-dev/bin/python scripts/train.py --config configs/train/smoke.yaml --output-dir runs/smoke
```

### CUDA Backbone Environments

Because upstream backbones pin incompatible versions of `transformers`, `diffusers`, and `timm`, install one backbone dependency group per virtual environment with `uv pip` (do not run `uv sync` across all groups at once). For **training** or HPSv3 evaluation, also create `.venv-hpsv3` (not needed for inference):

```bash
# Example: MiniT2I + HPSv3 scorer
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python --group minit2i
uv pip install --python .venv/bin/python --no-deps -e .

# Optional: only required for training / HPSv3 evaluation (not for scripts/infer.py)
uv venv --python 3.10 .venv-hpsv3
uv pip install --python .venv-hpsv3/bin/python --group hpsv3

source .venv/bin/activate
```

For any other backbone, swap `minit2i` for its dependency group below (use `uv venv --clear --python 3.10 .venv` when switching backbones):

| Backbone | Dependency group | Upstream code & base weights |
| --- | --- | --- |
| MiniT2I B/16 | `minit2i` | Auto-downloads from `MiniT2I/MiniT2I` at the revision pinned in the YAML. |
| MiniT2I B/16 MeanFlow | `minit2i` + `meanflow-convert` | Download `MiniT2I/MiniT2I-B-16-MF-jax` (`922ce3b5`) to `models/MiniT2I-B-16-MF-jax/`, then convert with `scripts/prepare_minit2i_mf_weights.py`. |
| RAEv2 SigLIP2-B | `raev2` | Clone [DiffusionBench](https://github.com/End2End-Diffusion/diffusion-bench) at `4848f0c9` into `diffusion-bench/`. Base weights auto-download. |
| Scale-RAE 2.4B / 9.8B | `scale-rae` | Clone [Scale-RAE](https://github.com/ZitengWangNYU/Scale-RAE) at `dab38002` into `Scale-RAE/`. Base weights & decoder IDs are in the YAMLs. |
| PixelUMM | `pixelumm` | Clone [PixelUMM](https://github.com/nv-tlabs/PixelUMM) at `e19e91aa` into `PixelUMM/`. Download `nvidia/PixelUMM` (`b621a914`, `S8-F22-R05/__SAVE_COMPLETE` + `S8-F22-R05/model/`) to `models/PixelUMM/`, and Qwen3-8B config/tokenizer (`b968826d`) to `models/qwen3-8b-config-tokenizer/`. |
| HiDream-O1-Image | `hidream-o1` | Clone [HiDream-O1-Image](https://github.com/HiDream-ai/HiDream-O1-Image) at `2c2d29ff` into `HiDream-O1-Image/`. Download `HiDream-ai/HiDream-O1-Image` to `models/HiDream-O1-Image/`. For FP8 (`hidream_o1_fp8.yaml`), also place `Comfy-Org/HiDream-O1-Image`'s `checkpoints/hidream_o1_image_fp8_scaled.safetensors` under `models/HiDream-O1-Image-comfy/`. |

<details>
<summary>Converting MiniT2I MeanFlow weights</summary>

```bash
uv pip install --python .venv/bin/python --group minit2i --group meanflow-convert
python scripts/prepare_minit2i_mf_weights.py \
  --checkpoint models/MiniT2I-B-16-MF-jax/checkpoint \
  --output models/minit2i_b16_mf_torch
```

</details>

---

## Config Conventions

- **`base:` inheritance**: configs can inherit from another YAML in the same directory and list only overrides (e.g., `configs/train/scale_rae_9_8b.yaml` inherits from `scale_rae_2_4b.yaml`; `hidream_o1_fp8.yaml` inherits from `hidream_o1.yaml`; `raev2_darwinian.yaml` overrides `search.inheritance`).
- **Multi-GPU execution**: `devices: auto` uses every visible CUDA GPU. Restrict GPUs with `CUDA_VISIBLE_DEVICES=0,1` or `--devices cuda:0 cuda:1`.
- **Two-stage MiniT2I reproduction**: the paper's MiniT2I run trains 29 generations with `configs/train/minit2i_parent.yaml`, then resumes with the 16-pixel HPSv3 crop via `scripts/train_minit2i_stage2.py`:
  ```bash
  python scripts/train.py --config configs/train/minit2i_parent.yaml --output-dir runs/minit2i --generations 29
  python scripts/train_minit2i_stage2.py --run-dir runs/minit2i --checkpoint runs/minit2i/checkpoint.json
  ```
  For a fresh single-stage run with the crop enabled from generation 0, use `configs/train/minit2i.yaml`.
- **EAM + JELLO curriculum**: set `search.warm_start_state` in a training config to the selected EAM state JSON and share the same NoRA basis.

---

## Baselines, Ablations, Evaluation & Video

All comparisons from the paper—adapters without loops, Efficient Adjoint Matching (EAM), test-time scaling (TTS), preference & compositional benchmarks, and zero-shot video transfer—are included:

| Task | Script | Config |
| --- | --- | --- |
| Main JELLO training | `scripts/train.py` | `configs/train/<backbone>.yaml` |
| Inheritance ablations (Darwinian / Frozen) | `scripts/train.py` | `configs/train/raev2_{darwinian,frozen}.yaml` |
| Adapters-only control (no loops) | `scripts/ablation_adapters_only.py` | `configs/baselines/adapters_only/<backbone>.yaml` |
| Efficient Adjoint Matching (EAM) baseline | `scripts/baseline_eam.py` | `configs/baselines/eam/<backbone>.yaml` |
| Test-time scaling (BoN / PSP / GLASS+FKS, standalone or +JELLO) | `scripts/baseline_tts.py` | `configs/baselines/tts/<backbone>.yaml` |
| IR-100 / HPDv3 / DrawBench / PickScore / HPSv3 eval | `scripts/eval_frontier.py` (+ `eval_frontier_hpsv3.py`) | `--run-dir runs/<name>` |
| GenEval / GenEval 2 / DPG-Bench | `scripts/eval_compositional.py` (+ `eval_geneval2.py`) | `--candidates runs/<name>/frontier.json` |
| PixelUMM zero-shot Text-to-Video (VBench) | `scripts/video_{prepare_prompts,generate,score}.py` | `configs/video/pixelumm.yaml` |

<details>
<summary>Example commands for baselines, evaluation, and text-to-video</summary>

**Adapters-only control:**
```bash
python scripts/ablation_adapters_only.py \
  --spec configs/baselines/adapters_only/raev2.yaml \
  --stage main --output-dir runs/raev2_adapters_only \
  --basis-dir runs/raev2/learned_states/nora_basis --devices 0 1
```

**Efficient Adjoint Matching (EAM) baseline:**
```bash
python scripts/baseline_eam.py \
  --config configs/baselines/eam/minit2i.yaml \
  --out runs/minit2i_eam --k 21 --eval-k 21 22 --eval-every 40 \
  --hours 24 --max-steps 1760 \
  --basis runs/minit2i/learned_states/nora_basis
```

**Test-time scaling (standalone or composed with JELLO via `--jello-arm NAME=SCHEDULE:STATE[:lg=G]`):**
```bash
python scripts/baseline_tts.py \
  --config configs/baselines/tts/raev2.yaml \
  --method bon --benchmark ir100 --budget paper_dense_n2 \
  --output-dir runs/raev2_bon --devices 0 \
  --hpsv3-python .venv-hpsv3/bin/python
```

**Frontier preference evaluation (IR-100 / DrawBench / HPDv3):**
```bash
python scripts/eval_frontier.py \
  --run-dir runs/raev2 --output-dir runs/raev2_ir100 \
  --prompts prompts/ImageRewardPrompts.txt --num-prompts 100 \
  --seed-offset 7654321 --pickscore --matched-references --devices 0
```

**PixelUMM zero-shot Text-to-Video (VBench):**
```bash
python scripts/video_prepare_prompts.py
python scripts/video_generate.py launch --config configs/video/pixelumm.yaml --out runs/vbench_video --gpus 0
python scripts/video_score.py launch --videos-root runs/vbench_video --results-dir runs/vbench_scores --gpus 0
python scripts/video_score.py aggregate --results-dir runs/vbench_scores
```

</details>

---

## Citation

```bibtex
@article{zhu2026jello,
  title   = {JELLO: Learning to Loop Diffusion Transformers for Reward Alignment},
  author  = {Zhu, Leo and Shrivastava, Abhinav and Aggarwal, Anirud},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```

*Placeholder entry: the final BibTeX will be updated with the arXiv version.*

## License

This repository is released under the [MIT License](LICENSE).
