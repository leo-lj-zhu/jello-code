"""CPU tests for loop genomes, model topologies, and backbone adapters."""

from __future__ import annotations

import pytest

from jello.genome.representation import LoopGenome, SegmentLoop, TimeSpecificLoopGenome
from jello.genome.topology import canonical_model_id, get_topology
from jello.models import families, hidream_o1


EXPECTED_BACKBONES = (
    ("scale_rae_dit2_4b", 32, "scale_rae"),
    ("scale_rae_dit9_8b", 32, "scale_rae"),
    ("raev2_siglip2_b", 30, "diffusionbench_rae"),
    ("minit2i_b16", 17, "minit2i"),
    ("minit2i_l16", 23, "minit2i"),
    ("pixelumm", 36, "pixelumm"),
    ("hidream_o1", 36, "hidream_o1"),
)


@pytest.mark.parametrize("model_id,num_blocks,family", EXPECTED_BACKBONES)
def test_topology_and_adapter_registration(model_id: str, num_blocks: int, family: str):
    topo = get_topology(model_id)
    assert topo.num_blocks == num_blocks
    adapter = families.get_model_adapter(model_id)
    assert adapter.family == family
    assert adapter.supports_loops
    assert adapter.supports_learned_state
    assert adapter.supports_adaptation


@pytest.mark.parametrize("model_id,num_blocks,_family", EXPECTED_BACKBONES)
def test_schedule_compilation_across_all_backbones(model_id: str, num_blocks: int, _family: str):
    adapter = families.get_model_adapter(model_id)
    steps = 6
    step_genomes = [
        LoopGenome(num_blocks=num_blocks, loops=(SegmentLoop(2, 4, 1),) if i == 0 else ())
        for i in range(steps)
    ]
    genome = TimeSpecificLoopGenome(num_blocks=num_blocks, step_genomes=tuple(step_genomes))
    restored = TimeSpecificLoopGenome.from_dict(genome.to_dict())
    assert restored.fingerprint == genome.fingerprint

    compiled = adapter.compile_schedule(
        genome, steps, num_blocks=num_blocks, loop_damping="block"
    )
    exec_calls = adapter.denoising_calls_for(steps)
    total_calls = sum(compiled.num_block_calls_per_step[:exec_calls])
    assert total_calls == exec_calls * num_blocks + 3


def test_hidream_o1_aliases_and_helpers():
    assert canonical_model_id("hidream") == "hidream_o1"
    assert canonical_model_id("HiDream-O1-Image") == "hidream_o1"

    pos = hidream_o1.gen_position_ids(rope_start=12, grid_h=2, grid_w=3)
    assert len(pos) == 3
    assert all(len(axis) == 1 + 2 * 3 for axis in pos)
    assert [axis[0] for axis in pos] == [12, 12, 12]
    assert [axis[-1] for axis in pos] == [4096, 4097, 4098]


def test_hidream_o1_patchify_roundtrip():
    torch = pytest.importorskip("torch")
    img = torch.randn(2, 3, 64, 96)
    tokens = hidream_o1.patchify(img)
    assert tokens.shape == (2, 6, 3 * 32 * 32)
    restored = hidream_o1.unpatchify(tokens, (2, 3))
    assert torch.equal(img, restored)
