# JELLO Checkpoints

All released JELLO checkpoints are hosted on Hugging Face under [**JELLO-Loop-DiTs**](https://huggingface.co/JELLO-Loop-DiTs).

- **Already in this repository (`checkpoints/<model>/`)**: each model's inference configuration (`config.yaml`), learned loop schedule (`schedule.json`), and learned loop gates + adapter metadata (`state.json`).
- **Hosted on Hugging Face (`learned_states/`)**: the trained NoRA adapter tensor (`learned_states/<sha256>.safetensors`) and its paired frozen NoRA SVD basis (`learned_states/nora_basis/`).

Each Hugging Face repo is self-contained (it also includes `schedule.json` and `state.json`), and matches `checkpoints/<model>/` directly.

## Available Checkpoints

Block calls count one classifier-free guidance branch (as reported in the paper). Scale-RAE schedules specify 12 flow points and execute 11 denoising steps.

| Backbone | Local name | Steps / Calls | Hugging Face Checkpoint | Base Model | Extra Variants |
| --- | --- | :---: | --- | --- | --- |
| Scale-RAE DiT-2.4B | `scale_rae_2_4b` | 11 / 468 | [`JELLO-Loop-DiTs/jello-scale-rae-dit-2.4b`](https://huggingface.co/JELLO-Loop-DiTs/jello-scale-rae-dit-2.4b) | `nyu-visionx/Scale-RAE-Qwen1.5B_DiT2.4B` | [`loop_guidance.yaml`](scale_rae_2_4b/loop_guidance.yaml) (820 calls, reuses JELLO weights), [`curriculum.yaml`](scale_rae_2_4b/curriculum.yaml) (473 calls) |
| Scale-RAE DiT-9.8B | `scale_rae_9_8b` | 11 / 452 | [`JELLO-Loop-DiTs/jello-scale-rae-dit-9.8b`](https://huggingface.co/JELLO-Loop-DiTs/jello-scale-rae-dit-9.8b) | `nyu-visionx/Scale-RAE-Qwen7B_DiT9.8B` | [`loop_guidance.yaml`](scale_rae_9_8b/loop_guidance.yaml) (740 calls, reuses JELLO weights), [`curriculum.yaml`](scale_rae_9_8b/curriculum.yaml) (449 calls) |
| RAEv2 SigLIP2-B | `raev2` | 8 / 291 | [`JELLO-Loop-DiTs/jello-raev2-siglip2-b`](https://huggingface.co/JELLO-Loop-DiTs/jello-raev2-siglip2-b) | `diffusion-bench/diffusion-bench` | [`curriculum.yaml`](raev2/curriculum.yaml) (255 calls) |
| MiniT2I B/16 | `minit2i` | 20 / 361 | [`JELLO-Loop-DiTs/jello-minit2i-b16`](https://huggingface.co/JELLO-Loop-DiTs/jello-minit2i-b16) | `MiniT2I/MiniT2I` | [`curriculum.yaml`](minit2i/curriculum.yaml) (345 calls) |
| MiniT2I B/16 MeanFlow | `minit2i_mf` | 3 / 57 | [`JELLO-Loop-DiTs/jello-minit2i-meanflow`](https://huggingface.co/JELLO-Loop-DiTs/jello-minit2i-meanflow) | `MiniT2I/MiniT2I-B-16-MF-jax` (converted) | — |
| PixelUMM (512 px) | `pixelumm` | 28 / 1124 | [`JELLO-Loop-DiTs/jello-pixelumm`](https://huggingface.co/JELLO-Loop-DiTs/jello-pixelumm) | `nvidia/PixelUMM` (`S8-F22-R05`) | [`curriculum.yaml`](pixelumm/curriculum.yaml) (16 steps / 637 calls) |

> **Note on variants**: Scale-RAE's `--variant loop_guidance` reuses the exact same `learned_states/` downloaded for the main JELLO checkpoint. EAM + JELLO (`curriculum.yaml`) schedules and gates are checked in here as well; place their corresponding adapter tensor in `learned_states/` to run them.

## Download Weights

Download one checkpoint or all six into `checkpoints/<model>/learned_states/`:

```bash
# List checkpoints and check which weights are already downloaded locally
python scripts/download_checkpoints.py --list

# Download a single checkpoint (e.g. MiniT2I or RAEv2)
python scripts/download_checkpoints.py minit2i

# Or download all six checkpoints
python scripts/download_checkpoints.py --all
```

Or use the Hugging Face CLI directly:

```bash
# Pull learned_states/ directly into the matching checkpoints/<model>/ folder
hf download JELLO-Loop-DiTs/jello-minit2i-b16 \
  --include "learned_states/*" --local-dir checkpoints/minit2i
```

After downloading, the directory layout is:

```text
checkpoints/<model>/
├── config.yaml                                  # tracked in repo
├── schedule.json                                # tracked in repo (and on HF)
├── state.json                                   # tracked in repo (and on HF)
└── learned_states/                              # downloaded from HF (gitignored)
    ├── <adapter_sha256>.safetensors
    └── nora_basis/
        ├── manifest.json
        └── *.safetensors
```

## Validate & Run Inference

Check that all config, schedule, and weight files are present (runs on CPU without loading model weights):

```bash
python scripts/infer.py --checkpoint minit2i --plan
```

Once the backbone's environment and base weights are set up (see [Setup](../README.md#setup)), generate images:

```bash
# Run a downloaded checkpoint by short name (or pass --download to auto-fetch weights)
python scripts/infer.py \
  --checkpoint minit2i --download \
  --prompt "a red bicycle leaning against a stone wall" \
  --seed 0 \
  --output runs/samples/minit2i.png

# Run Scale-RAE with Loop Guidance (reuses the main Scale-RAE JELLO weights)
python scripts/infer.py \
  --checkpoint scale_rae_2_4b --variant loop_guidance \
  --prompt "a red bicycle leaning against a stone wall" \
  --seed 0 \
  --output runs/samples/scale_rae_lg.png

# Or point directly at any standalone Hugging Face download directory
hf download JELLO-Loop-DiTs/jello-minit2i-b16 --local-dir /tmp/jello-minit2i
python scripts/infer.py \
  --config configs/train/minit2i.yaml \
  --schedule /tmp/jello-minit2i/schedule.json \
  --state /tmp/jello-minit2i/state.json \
  --prompt "a red bicycle leaning against a stone wall" \
  --seed 0 --output runs/samples/minit2i.png
```
