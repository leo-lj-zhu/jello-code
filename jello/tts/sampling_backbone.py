"""CPU-safe schedule and learned-state contract for JELLO test-time scaling."""

from __future__ import annotations

from dataclasses import fields


def sampling_runtime(config):
    """Restore the exported adapter spec, rejecting conflicting runtime settings."""
    from jello.adapters.lora import AdapterSpec

    runtime = dict(config.runtime)
    if config.scaling_backbone != "jello":
        return runtime
    from jello.genome.topology import canonical_model_id

    if canonical_model_id(config.model_name).startswith("scale_rae"):
        # The generator's historical defaults rebuild a short shifted grid and
        # infer program indices linearly from sigma. Neither is the table's
        # retrained JELLO protocol, including via the direct comparison API.
        for key, value in (("rae_sampler_schedule", "upstream"), ("rae_step_dispatch", "call_index")):
            if runtime.get(key) != value:
                raise ValueError(f"Scale-RAE JELLO scaling requires {key}={value!r}; refusing legacy noise-step mapping")
    state = config.learned_state or {}
    recorded = state.get("adapter")
    if recorded:
        spec = AdapterSpec(**recorded)
        for field in fields(spec):
            key = "rae_adapter_" + field.name
            value = getattr(spec, field.name)
            existing = runtime.get(key, value)
            if field.name == "targets":
                existing = tuple(existing.split(",")) if isinstance(existing, str) else tuple(existing)
            if existing != value:
                raise ValueError(f"{key} conflicts with the JELLO learned state")
            runtime[key] = value
    spec = AdapterSpec.from_config(type("Runtime", (), runtime)())
    if spec.enabled and not state.get("adapter_ref"):
        raise ValueError("JELLO adapters require learned_state.adapter_ref; refusing to reset trained weights")
    if state.get("adapter_ref") and not spec.enabled:
        raise ValueError("JELLO adapter_ref requires an enabled adapter spec")
    # The arm spec (``--jello-arm NAME=...:lg=G``) and the cost model use ``loop_guidance``; the generator reads
    # ``rae_loop_guidance`` and EvaluationConfig.from_mapping silently drops unknown keys, so without this the
    # extra plain pass was counted but never run (LG rows identical to plain JELLO).
    if runtime.get("loop_guidance") is not None and canonical_model_id(config.model_name) != "minit2i_b16":
        runtime["rae_loop_guidance"] = float(runtime["loop_guidance"])   # MiniT2I has no LG path (cost-only)
    return runtime


def sampling_schedule(config, num_calls):
    """Compile at the exported horizon; Scale-RAE uses K points for K-1 calls."""
    from jello.genome.representation import LoopGenome
    from jello.genome.topology import canonical_model_id

    family = canonical_model_id(config.model_name)
    if family == "pixelumm":
        from jello.models.pixelumm import compile_schedule
    elif family == "hidream_o1":
        from jello.models.hidream_o1 import compile_schedule
    elif family == "raev2_siglip2_b":
        from jello.models.raev2 import compile_schedule
    elif family == "minit2i_b16":
        from jello.models.minit2i import compile_schedule
    else:
        from jello.models.scale_rae import compile_schedule

    blocks = {"pixelumm": 36, "hidream_o1": 36, "raev2_siglip2_b": 30, "minit2i_b16": 17}.get(family, 32)
    points = int(num_calls) + int(family.startswith("scale_rae"))
    raw = config.loop_genome if config.scaling_backbone == "jello" else LoopGenome(blocks)
    damping = raw.get("loop_damping") if isinstance(raw, dict) else None
    schedule = compile_schedule(raw, points, num_blocks=blocks, loop_damping=damping)
    costs = list(schedule.num_block_calls_per_step[:int(num_calls)])
    guidance = config.runtime.get("loop_guidance")
    if config.scaling_backbone == "jello" and guidance is not None and float(guidance) != 1:
        costs = [cost + (blocks if genome.loops else 0)
                 for cost, genome in zip(costs, schedule.step_genomes)]
    return schedule, tuple(costs)


def block_calls(config, method, settings):
    """Count each live particle against its actual call-specific JELLO program."""
    from jello.tts.runner import default_psp_schedule
    from jello.tts.fks import TransitionConfig

    _, costs = sampling_schedule(config, int(settings["num_steps"]))
    if method == "bon":
        return int(settings["num_candidates"]) * sum(costs)
    if method == "psp":
        from jello.tts.runner import PruningSchedule

        if "prune_steps" in settings:
            schedule = PruningSchedule(
                len(costs), int(settings["initial_candidates"]),
                tuple(settings["prune_steps"]), tuple(settings["keep_counts"]),
                float(settings.get("target_multiplier", settings["num_candidates"])),
            )
        else:
            schedule = default_psp_schedule(len(costs), bon_samples=int(settings["num_candidates"]))
        return sum(cost * schedule.count_at_step(i + 1) for i, cost in enumerate(costs))
    transition = TransitionConfig(**settings)
    total = sum(costs)
    if not transition.reuse_preview and method != "glass":
        total += sum(costs[step] for step in transition.segment_edges[1:-1])
    return transition.num_particles * total
