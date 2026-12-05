"""MiniT2I-B/16-MF: the released four-step Mean Flow student, ported from JAX.

Upstream release: Hugging Face ``MiniT2I/MiniT2I-B-16-MF-jax`` (an Orbax
checkpoint holding the student ``net`` and the frozen diffusion teacher
``pt_net``) with code on the ``mean_flow_distill`` branch of
``PeppaKing8/minit2i-jax`` (``models/mean_flow_mmjit.py``, ``models/mean_flow.py``).
``scripts/prepare_minit2i_mf_weights.py`` writes the student as a torch
safetensors file whose keys are this module's state dict.

The student is the released MM-JiT B/16 (same joint blocks, text preamble,
patch embedder and final layer, reused here from the pinned torch release)
plus 20 auxiliary prefix tokens on the text stream: pooled-context (8),
guidance scale omega (4), guidance interval t_min / t_max (2 + 2) and step
size h (4).  The joint blocks leave those prefix tokens unrotated; the text
preamble rotates them with the text.  Guidance is an input, so each step is
one forward pass (no unconditional branch).

Time runs upstream's way inside this module: t = 1 is noise, t = 0 is data,
z_t = (1 - t) x + t * noise with noise of std 2.  The network predicts the
clean image x for step size h, the mean velocity is u = (z - x) / clip(t, 0.05, 1),
and a step from t to r is z_r = z_t - (t - r) u (``mean_flow.sample_one_step``).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from .minit2i import HF_REPO, HF_REVISION, MiniT2IImageGenerator, load_runtime
from .pixelumm import execute_program, loop_gate_key

JAX_REPO = "MiniT2I/MiniT2I-B-16-MF-jax"
JAX_REVISION = "922ce3b5d66c28e895add8e9d93f576eea88584e"
CODE_REVISION = "eeee6065217168fb553150462c8914ab65db89fe"
WEIGHTS_FILE = "model.safetensors"
#: ``configs/eval_distill_config_b16.yml``: four steps, omega 12 inside [0.2, 0.8].
NUM_STEPS = 4
GUIDANCE_SCALE = 12.0
GUIDANCE_INTERVAL = (0.2, 0.8)
#: ``MeanFlowMMJiT`` defaults, in token order of ``_build_aux_tokens``.
AUX_TOKENS = (("context", 8), ("omega", 4), ("t_min", 2), ("t_max", 2), ("time", 4))
NUM_AUX_TOKENS = sum(count for _, count in AUX_TOKENS)


def _module_classes():
    import torch
    from torch import nn

    class MeanFlowMMJiT(nn.Module):
        """``MeanFlowMMJiT`` over the torch release's ``DiffusionModel`` modules."""

        def __init__(self, runtime, attention="upstream"):
            super().__init__()
            self.runtime = runtime
            self.attention = attention
            self.model = runtime.DiffusionModel(runtime.MMJiTConfig())
            cfg = self.model.cfg
            width, txt_input = cfg.hidden_size, cfg.txt_input_size
            self.aux_pooled_embedder = nn.Linear(txt_input, width, bias=False)
            for name in ("h", "omega", "t_min", "t_max"):
                setattr(self, f"{name}_embedder", runtime.TimestepEmbedder(width))
            for name, count in AUX_TOKENS:
                setattr(self, f"{name}_tokens", nn.Parameter(torch.zeros(1, count, width)))

        @property
        def mmjit_config(self):
            return self.model.cfg

        def _aux_tokens(self, h, omega, t_min, t_max, pooled):
            embeds = {
                "context": self.aux_pooled_embedder(pooled),
                "omega": self.omega_embedder(1 - 1 / omega),
                "t_min": self.t_min_embedder(t_min),
                "t_max": self.t_max_embedder(t_max),
                "time": self.h_embedder(h),
            }
            return torch.cat(
                [getattr(self, f"{name}_tokens") + embeds[name][:, None] for name, _ in AUX_TOKENS],
                dim=1,
            )

        def _joint(self, block, x, txt):
            """``MeanFlowMMJiTBlock``: the release block, prefix tokens left unrotated."""
            import torch.nn.functional as F

            b, li, _ = x.shape
            lt = txt.shape[1]
            heads, dim = block.num_heads, block.head_dim
            qkv_i = block.img_qkv(block.img_norm1(x)).reshape(b, li, 3, heads, dim)
            qkv_t = block.txt_qkv(block.txt_norm1(txt)).reshape(b, lt, 3, heads, dim)
            q_i, k_i, v_i = qkv_i[:, :, 0], qkv_i[:, :, 1], qkv_i[:, :, 2]
            q_t, k_t, v_t = qkv_t[:, :, 0], qkv_t[:, :, 1], qkv_t[:, :, 2]
            q = torch.cat([block.q_norm(q_t), block.q_norm(q_i)], dim=1)
            k = torch.cat([block.k_norm(k_t), block.k_norm(k_i)], dim=1)
            n = NUM_AUX_TOKENS
            q = torch.cat([q[:, :n], block.rope(q, txt_len=lt)[:, n:]], dim=1)
            k = torch.cat([k[:, :n], block.rope(k, txt_len=lt)[:, n:]], dim=1)
            v = torch.cat([v_t, v_i], dim=1)
            if self.attention == "sdpa":
                out = F.scaled_dot_product_attention(
                    q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
                ).transpose(1, 2)
            else:
                attn = torch.einsum("bqhd,bkhd->bhqk", q, k) * dim**-0.5
                out = torch.einsum("bhqk,bkhd->bqhd", attn.softmax(dim=-1), v)
            x = x + block.img_attn_proj(out[:, lt:].reshape(b, li, -1))
            txt = txt + block.txt_attn_proj(out[:, :lt].reshape(b, lt, -1))
            x = x + block.img_mlp(block.img_norm2(x))
            txt = txt + block.txt_mlp(block.txt_norm2(txt))
            return x, txt

        def forward(
            self,
            img,
            h,
            omega,
            t_min,
            t_max,
            context,
            attn_mask,
            genome=None,
            *,
            loop_damping="block",
            gate_fn=None,
            grad_checkpoint=False,
        ):
            """Clean-image prediction (N, 3, 512, 512) for step size ``h``.

            Upstream also passes t; it only feeds ``t_embedder``, whose output
            the student discards, so it is not an input here.  ``genome`` (a
            ``LoopGenome`` over the joint blocks) loops both streams together
            with shared weights; without loops the plain upstream path runs.
            """
            if genome is None or not genome.loops:
                # Preserve the exact upstream baseline (including matmul layouts).
                if grad_checkpoint and torch.is_grad_enabled():
                    from torch.utils.checkpoint import checkpoint

                    return checkpoint(
                        self._forward, img, h, omega, t_min, t_max, context, attn_mask,
                        use_reentrant=False,
                    )
                return self._forward(img, h, omega, t_min, t_max, context, attn_mask)
            return self._forward(
                img, h, omega, t_min, t_max, context, attn_mask,
                genome=genome, loop_damping=loop_damping, gate_fn=gate_fn,
                grad_checkpoint=grad_checkpoint,
            )

        def _forward(
            self,
            img,
            h,
            omega,
            t_min,
            t_max,
            context,
            attn_mask,
            genome=None,
            loop_damping="block",
            gate_fn=None,
            grad_checkpoint=False,
        ):
            net, cfg = self.model.net, self.model.cfg
            rows = len(img)

            def vec(value):
                value = torch.as_tensor(value, device=img.device, dtype=torch.float32)
                return value.expand(rows) if value.ndim == 0 else value.reshape(rows)

            dtype = net.txt_embedder.weight.dtype
            context = torch.where(
                attn_mask.to(context.device)[:, :, None] > 0.5,
                context,
                net.mask_token.to(dtype=context.dtype),
            ).to(dtype)
            x = net.img_embedder(img.to(dtype))
            x = x + self.runtime.get_2d_sincos_pos_embed(
                cfg.hidden_size, net.latent_img_size, x.device, x.dtype
            )[None]
            pooled = context.mean(dim=1)
            aux = self._aux_tokens(vec(h), vec(omega), vec(t_min), vec(t_max), pooled)
            txt = torch.cat([aux.to(dtype), net.txt_embedder(context)], dim=1)
            for block in net.txt_preamble_blocks:
                txt = block(txt)
            txt_len = txt.shape[1]
            if genome is None or not genome.loops:
                for block in net.double_blocks:
                    x, txt = self._joint(block, x, txt)
                out = net.final_layer(torch.cat([txt, x], dim=1))
            else:

                def call(i, state):
                    def forward(value):
                        image, text = self._joint(
                            net.double_blocks[i], value[:, txt_len:], value[:, :txt_len]
                        )
                        return torch.cat([text, image], dim=1)

                    if grad_checkpoint and torch.is_grad_enabled():
                        from torch.utils.checkpoint import checkpoint

                        return checkpoint(forward, state, use_reentrant=False)
                    return forward(state)

                state = execute_program(
                    torch.cat([txt, x], dim=1),
                    genome,
                    call,
                    loop_damping=loop_damping,
                    gate_fn=gate_fn,
                )
                out = net.final_layer(state)
            return net.unpatchify(out[:, txt_len:])

    return MeanFlowMMJiT


def build_model(*, attention="upstream", revision=HF_REVISION):
    """Uninitialized student on the torch release's pinned module code."""
    return _module_classes()(load_runtime(HF_REPO, revision), attention=attention)


def load_weights(model, weights_dir):
    """Load ``model.safetensors`` (strict) and return the conversion record."""
    from safetensors.torch import load_file

    weights_dir = Path(weights_dir)
    path = weights_dir / WEIGHTS_FILE
    record = json.loads((weights_dir / "conversion.json").read_text())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if record.get("sha256") != digest:
        raise ValueError(f"{path} does not match its conversion record")
    if (record.get("source_repo"), record.get("source_revision")) != (JAX_REPO, JAX_REVISION):
        raise ValueError(f"{path} was not converted from {JAX_REPO}@{JAX_REVISION}")
    model.load_state_dict(load_file(path), strict=True)
    return record


def mean_flow_sample(model, noise, context, attn_mask, *, num_steps=NUM_STEPS,
                     omega=GUIDANCE_SCALE, interval=GUIDANCE_INTERVAL, step_loops=None):
    """``mean_flow.generate``: ``num_steps`` uniform steps from t = 1 (noise) to 0.

    ``step_loops(i)`` (optional) returns step ``i``'s loop keywords for the
    network (``genome``, ``loop_damping``, ``gate_fn``, ``grad_checkpoint``).
    """
    import torch

    grid = torch.linspace(1.0, 0.0, num_steps + 1, device=noise.device, dtype=torch.float32)
    z = noise
    for i in range(num_steps):
        z = mean_flow_step(model, z, grid[i], grid[i + 1], context, attn_mask,
                           omega=omega, interval=interval,
                           **(step_loops(i) if step_loops else {}))[0]
    return z


def mean_flow_step(model, z, t, r, context, attn_mask, *, omega=GUIDANCE_SCALE,
                   interval=GUIDANCE_INTERVAL, **loops):
    """One ``sample_one_step``; returns (z_r, the network's clean prediction).

    ``loops`` are the network's loop keywords; none keeps the plain call.
    """
    t = float(t)
    clean = model(z, t - float(r), omega, interval[0], interval[1], context, attn_mask, **loops)
    u = (z - clean.to(z.dtype)) / min(max(t, 0.05), 1.0)
    return z - (t - float(r)) * u, clean


class MiniT2IMFImageGenerator(MiniT2IImageGenerator):
    """The four-step Mean Flow student behind the MiniT2I generator protocol.

    Prompt encoding, seeded noise (randn * 2) and the uint8 conversion are the
    diffusion generator's; the sampler and network are upstream's MF ones.
    Looped schedules (shared-weight repeats of the joint blocks, the 20 prefix
    tokens staying unrotated), LoRA/NoRA adapters, learned loop gates and
    gradients through the four steps follow the diffusion generator's protocol
    (``set_loop_schedule`` is inherited); EAM is not supported.
    """

    variant = "mf"

    def __init__(self, config):
        super().__init__(config)
        if self.model_key != "minit2i_b16":
            raise ValueError("the Mean Flow release is B/16 only")
        if config.transformer_weights in (None, "", HF_REPO):
            raise ValueError("transformer_weights must be the converted MF weights directory")
        self.root = str(config.transformer_weights)
        self.conversion = None

    def _load_model(self):
        if self.model is None:
            import torch

            dtype = (
                torch.bfloat16
                if str(self.config.dtype) in ("bf16", "bfloat16")
                else torch.float32
            )
            model = build_model(attention=self.attention, revision=self.revision)
            self.conversion = load_weights(model, self.root)
            self._runtime = model.runtime
            self.model = model.to(device=self.device, dtype=dtype).eval().requires_grad_(False)
        return self.model

    def create_diffusion_pipeline(self):
        self.diffusion_pipeline = SimpleNamespace(transformer=self._load_model())
        return self.diffusion_pipeline

    def _velocity(self, x, t, step, conditioning):
        raise NotImplementedError("the MF student has no instantaneous velocity; use mf_clean")

    def _step_loops(self, step):
        """Loop keywords of the network call at ``step`` (the installed schedule's)."""
        schedule = self._schedule
        if schedule is None:
            return {}
        genome = schedule.genome_at(step)

        def gate(_, loop):
            return self._gates[loop_gate_key(step, loop, static=schedule.is_static)].clamp(0, 2)

        return dict(
            genome=genome,
            loop_damping=schedule.loop_damping,
            gate_fn=gate,
            grad_checkpoint=self._trainable and self.grad_checkpoint,
        )

    def mf_clean(self, z, t, h, conditioning, genome=None):
        """Clean prediction at noise time ``t`` (1 = noise) for step size ``h``.

        ``genome`` loops this call (frozen: no schedule gates); default no loops.
        """
        del t  # the student ignores t (see MeanFlowMMJiT.forward)
        dtype = next(self.model.parameters()).dtype
        loops = {} if genome is None else {"genome": genome}
        return self.model(
            z.to(dtype), h, self.guidance_scale, *GUIDANCE_INTERVAL,
            conditioning.context.to(device=z.device, dtype=dtype),
            conditioning.attn_mask.to(z.device),
            **loops,
        )

    def _sample(self, conditionings, seeds):
        """Final pixel-space samples of the installed schedule (before clamping)."""
        import torch

        self.create_diffusion_pipeline()
        if not seeds or len(conditionings) != len(seeds):
            raise ValueError("one seed per nonempty conditioning row is required")
        dtype = next(self.model.parameters()).dtype
        noise = torch.cat(
            [
                torch.randn(
                    (1, 3, 512, 512),
                    device=self.device,
                    dtype=dtype,
                    generator=torch.Generator(device=self.device).manual_seed(int(seed)),
                )
                * 2
                for seed in seeds
            ]
        )
        cond = conditionings.to(self.device)
        # Gradients are the caller's choice (the evaluator's ``enable_grad``/``no_grad``).
        return mean_flow_sample(
            self.model, noise, cond.context.to(dtype), cond.attn_mask,
            num_steps=self.num_inference_steps, omega=self.guidance_scale,
            step_loops=self._step_loops,
        )

    # generate_image_tensor_batch is the parent's (``_sample``, latent sink, then upstream's
    # 127.5 * x + 128 and uint8 range; the clamp to [-1, 1] first changes no pixel).

    # -- EAM assumes the diffusion Euler velocity with CFG rows, which this student lacks.

    def _eam_unsupported(self, *args, **kwargs):
        raise NotImplementedError("EAM is not implemented for the MF student")

    eam_t_grid = eam_call_indices = eam_sample = eam_decode = _eam_unsupported
    eam_velocity = eam_base_velocity = _eam_call = _eam_unsupported

    def provenance(self):
        record = super().provenance()
        record.update(
            backend="minit2i_mf",
            variant=self.variant,
            sampler="mean_flow_1_to_0",
            cfg_rows_per_image=1,
            jax_repo=JAX_REPO,
            jax_revision=JAX_REVISION,
            code_revision=CODE_REVISION,
            weights_sha256=(self.conversion or {}).get("sha256"),
            guidance_interval=list(GUIDANCE_INTERVAL),
        )
        return record
