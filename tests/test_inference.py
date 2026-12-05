"""CPU tests for ``jello.inference``, ``scripts/infer.py``, and ``scripts/download_checkpoints.py``."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image

from jello.genome.representation import LoopGenome, SegmentLoop, TimeSpecificLoopGenome
from jello.inference import CHECKPOINT_HF_REPOS, JelloInference


REPO_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_YAMLS = sorted((REPO_ROOT / "checkpoints").rglob("*.yaml"))


@pytest.mark.parametrize(
    "config_path",
    CHECKPOINT_YAMLS,
    ids=lambda p: str(p.relative_to(REPO_ROOT / "checkpoints")),
)
def test_all_released_checkpoints_validate_with_plan(config_path: Path):
    pipe = JelloInference.from_checkpoint(config_path, device="cpu")
    plan = pipe.plan()
    assert plan["steps"] > 0
    assert plan["block_calls"] > 0
    assert plan["genome_sha256"]
    assert plan["adapter_sha256"]
    if config_path.name in {"config.yaml", "loop_guidance.yaml"}:
        assert plan["hf_repo"] == CHECKPOINT_HF_REPOS[config_path.parent.name]
    # CLI --plan must match library plan
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "infer.py"), "--checkpoint", str(config_path), "--plan"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    cli_plan = json.loads(proc.stdout)
    assert cli_plan["model"] == plan["model"]
    assert cli_plan["block_calls"] == plan["block_calls"]
    assert cli_plan["genome_sha256"] == plan["genome_sha256"]
    assert cli_plan["hf_repo"] == plan["hf_repo"]


@pytest.mark.parametrize("org", ["jello-diffusion", "JELLO-Loop-DiTs"])
def test_checkpoint_shorthand_hf_repo_and_variant_lookup(org):
    by_short = JelloInference.from_checkpoint("raev2", device="cpu")
    by_hf = JelloInference.from_checkpoint(f"{org}/jello-raev2-siglip2-b", device="cpu")
    assert by_short.spec.block_calls == 291
    assert by_hf.spec.block_calls == 291
    assert by_hf.spec.hf_repo == by_short.spec.hf_repo
    assert by_short.spec.hf_repo == "jello-diffusion/jello-raev2-siglip2-b"
    assert by_short.spec.state_dir == (REPO_ROOT / "checkpoints" / "raev2" / "learned_states").resolve()

    base = JelloInference.from_checkpoint("scale_rae_2_4b", device="cpu")
    curr = JelloInference.from_checkpoint("scale_rae_2_4b", variant="curriculum", device="cpu")
    lg = JelloInference.from_checkpoint("scale_rae_2_4b", variant="loop_guidance", device="cpu")
    assert base.spec.block_calls == 468
    assert curr.spec.block_calls == 473
    assert lg.spec.block_calls == 820
    assert lg.spec.hf_repo == "jello-diffusion/jello-scale-rae-dit-2.4b"


def test_hf_downloaded_folder_layout_auto_resolved(tmp_path):
    """Simulate a standalone `hf download jello-diffusion/jello-raev2-siglip2-b` folder."""

    src = REPO_ROOT / "checkpoints" / "raev2"
    hf_dir = tmp_path / "jello-raev2"
    ls_dir = hf_dir / "learned_states"
    basis_dir = ls_dir / "nora_basis"
    basis_dir.mkdir(parents=True)

    schedule = json.loads((src / "schedule.json").read_text(encoding="utf-8"))
    state = json.loads((src / "state.json").read_text(encoding="utf-8"))
    (hf_dir / "schedule.json").write_text(json.dumps(schedule), encoding="utf-8")
    (hf_dir / "state.json").write_text(json.dumps(state), encoding="utf-8")

    # Populate dummy files matching the HF learned_states/ structure
    adapter_file = hf_dir / state["adapter_ref"]
    adapter_file.write_bytes(b"stub")
    (basis_dir / "basis_0.safetensors").write_bytes(b"stub")
    (basis_dir / "manifest.json").write_text(
        json.dumps({"files": {"0": "basis_0.safetensors"}}), encoding="utf-8"
    )

    pipe = JelloInference.from_files(
        REPO_ROOT / "configs" / "train" / "raev2.yaml",
        schedule=hf_dir / "schedule.json",
        state=hf_dir / "state.json",
        device="cpu",
    )
    assert pipe.spec.ready is True
    assert pipe.spec.weights_path == adapter_file.resolve()
    assert pipe.spec.state_dir == ls_dir.resolve()
    assert pipe.spec.basis_dir == basis_dir.resolve()


def test_missing_weights_error_mentions_hf_commands():
    pipe = JelloInference.from_checkpoint("raev2", device="cpu")
    if pipe.spec.ready:
        pytest.skip("local weights already present")
    with pytest.raises(FileNotFoundError) as exc_info:
        pipe.load()
    msg = str(exc_info.value)
    assert "jello-diffusion/jello-raev2-siglip2-b" in msg
    assert "scripts/download_checkpoints.py raev2" in msg
    assert "--download" in msg


def test_download_checkpoints_cli_list_and_dry_run():
    list_proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "download_checkpoints.py"), "--list"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    for name, repo in CHECKPOINT_HF_REPOS.items():
        assert name in list_proc.stdout
        assert repo in list_proc.stdout

    dry_proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "download_checkpoints.py"), "--all", "--dry-run"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert len(dry_proc.stdout.strip().splitlines()) == len(CHECKPOINT_HF_REPOS)
    assert 'hf download jello-diffusion/jello-minit2i-b16 --include "learned_states/*" --local-dir checkpoints/minit2i' in dry_proc.stdout


def test_from_files_no_loop_and_custom_schedule(tmp_path):
    noloop = JelloInference.from_files(
        REPO_ROOT / "configs" / "train" / "raev2.yaml",
        no_loop=True,
        steps=10,
        device="cpu",
    )
    plan = noloop.plan()
    assert plan["is_no_loop"] is True
    assert plan["steps"] == 10
    assert plan["block_calls"] == 300
    assert plan["ready"] is True

    genome = TimeSpecificLoopGenome(
        num_blocks=30,
        step_genomes=tuple(
            LoopGenome(num_blocks=30, loops=(SegmentLoop(5, 8, 1),) if i == 0 else ())
            for i in range(8)
        ),
    )
    sched_path = tmp_path / "schedule.json"
    sched_path.write_text(json.dumps(genome.to_dict()), encoding="utf-8")
    custom = JelloInference.from_files(
        REPO_ROOT / "configs" / "train" / "raev2_frozen.yaml",
        schedule=sched_path,
        device="cpu",
        overrides={"rae_adapter_rank": 0},
    )
    assert custom.spec.block_calls == 8 * 30 + 4
    assert custom.spec.ready is True


def test_from_run_directory(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    genome = TimeSpecificLoopGenome(
        num_blocks=36,
        step_genomes=tuple(
            LoopGenome(num_blocks=36, loops=(SegmentLoop(10, 12, 1),) if i == 0 else ())
            for i in range(8)
        ),
    )
    (run_dir / "config.json").write_text(
        json.dumps(
            {
                "evaluation": {
                    "model_name": "hidream_o1",
                    "denoising_steps": 8,
                    "height": 512,
                    "width": 512,
                    "rae_adapter_rank": 0,
                }
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "search_result.json").write_text(
        json.dumps(
            {
                "pareto_front": [
                    {
                        "genome": genome.to_dict(),
                        "evaluation": {"reward": 1.25, "compute": 291.0},
                        "context": {"denoising_steps": 8},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    pipe = JelloInference.from_run(run_dir, device="cpu")
    assert pipe.spec.config.model_name == "hidream_o1"
    assert pipe.spec.steps == 8
    assert pipe.spec.block_calls == 8 * 36 + 3
    assert pipe.spec.ready is True


def test_infer_cli_generates_mocked_outputs(tmp_path):
    from scripts import infer as infer_cli

    class _FakeGenerator:
        def encode_prompts(self, prompts):
            return {"prompts": list(prompts)}

        def generate_images(self, embeddings, *, images_per_prompt=1, **kwargs):
            return [
                [Image.new("RGB", (16, 16), (i * 50, j * 50, 120)) for j in range(images_per_prompt)]
                for i, _ in enumerate(embeddings["prompts"])
            ]

    out_dir = tmp_path / "samples"
    with patch.object(JelloInference, "load", return_value=_FakeGenerator()):
        rc = infer_cli.main(
            [
                "--config",
                str(REPO_ROOT / "configs" / "train" / "raev2.yaml"),
                "--no-loop",
                "--steps",
                "8",
                "--prompt",
                "first prompt",
                "--prompt",
                "second prompt",
                "--seeds",
                "0",
                "1",
                "--output-dir",
                str(out_dir),
            ]
        )
    assert rc == 0
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["samples"]) == 4
    for row in manifest["samples"]:
        assert (out_dir / row["image"]).is_file()
