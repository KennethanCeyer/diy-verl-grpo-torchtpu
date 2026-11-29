"""Native Gemma 3 TorchTitan model & VeRL TPU plugin registration.

Extends ``verl-hardware-plugin`` and ``google-pytorch/torchtitan`` to support
Google **Gemma 3** (``gemma3_text`` / ``Gemma3ForCausalLM``) natively on Cloud
TPU v6e with:
  - Zero-centered FP32 RMSNorm (``1.0 + weight``) across all 4 block norms + QK-norm
  - ``sqrt(hidden_size)`` embedding normalization
  - Alternating sliding-window local attention (window=512, RoPE theta=10,000) and
    full global attention every 6th layer (RoPE theta=1,000,000) lowered to Pallas
    ``TPUSplashAttention`` via ``verl_hardware_plugin.install_tpu_attention``
  - GeGLU feed-forward (``gelu(approximate="tanh")``)
  - Tied ``tok_embeddings`` / ``lm_head`` weights with 1:1 Hugging Face &
    ``vllm-torchtpu`` ``tpu-sync`` parameter mapping

Activated automatically when included in ``VERL_USE_EXTERNAL_MODULES``:
    export VERL_USE_EXTERNAL_MODULES=verl_hardware_plugin,plugins.gemma3_torchtitan_tpu
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.checkpoint import HuggingFaceStorageReader

from torchtitan.distributed.pipeline_parallel import pipeline_llm
from torchtitan.models.common import (
    CosSinRoPE,
    Embedding,
    Linear,
    TransformerBlock,
)
from torchtitan.models.common.attention import (
    AttentionMasksType,
    GQAttention,
    QKVLinear,
    VarlenInnerAttention,
    segment_ids_from_positions,
)
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.common.feed_forward import FeedForward
from torchtitan.models.common.param_init import skip_param_init
from torchtitan.models.utils import (
    get_nparams_and_active_nparams,
    quadratic_attention_flops_per_token,
)
from torchtitan.protocols.model_spec import ModelSpec
from torchtitan.protocols.module import Module
from torchtitan.protocols.state_dict_adapter import BaseStateDictAdapter

logger = logging.getLogger(__name__)

_LINEAR_INIT: dict[str, Callable] = {
    "weight": partial(nn.init.normal_, std=0.02),
    "bias": nn.init.zeros_,
}
_ZERO_NORM_INIT: dict[str, Callable] = {"weight": nn.init.zeros_}
_EMBEDDING_INIT: dict[str, Callable] = {"weight": partial(nn.init.normal_, std=0.02)}
_EMBEDDING_SKIP_INIT: dict[str, Callable] = {"weight": skip_param_init}


# ---------------------------------------------------------------------------
# 1. Gemma 3 Building Blocks (100% parity with HF Gemma3ForCausalLM)
# ---------------------------------------------------------------------------


class Gemma3RMSNorm(Module):
    """Zero-centered RMSNorm matching Hugging Face ``Gemma3RMSNorm``."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        normalized_shape: int
        eps: float = 1e-6

    def __init__(self, config: Config):
        super().__init__()
        self.eps = config.eps
        self.normalized_shape = config.normalized_shape
        self.weight = nn.Parameter(torch.zeros(config.normalized_shape))

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        pass

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.weight)

    def init_weights(self, **kwargs) -> None:
        self.reset_parameters()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        normed = x_f32 * torch.rsqrt(x_f32.pow(2).mean(-1, keepdim=True) + self.eps)
        out = normed * (1.0 + self.weight.float())
        return out.type_as(x)


class Gemma3FeedForward(FeedForward):
    """GeGLU feed-forward (``gelu_pytorch_tanh``) used in Gemma 3."""

    @dataclass(kw_only=True, slots=True)
    class Config(FeedForward.Config):
        pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.gelu(self.w1(x), approximate="tanh") * self.w3(x))


class Gemma3TransformerBlock(TransformerBlock):
    """Gemma 3 decoder layer with 4 zero-centered RMSNorms (pre + post attn/FFN)."""

    @dataclass(kw_only=True, slots=True)
    class Config(TransformerBlock.Config):
        attention_norm: Gemma3RMSNorm.Config  # type: ignore[assignment]
        post_attention_norm: Gemma3RMSNorm.Config
        ffn_norm: Gemma3RMSNorm.Config  # type: ignore[assignment]
        post_ffn_norm: Gemma3RMSNorm.Config
        feed_forward: Gemma3FeedForward.Config  # type: ignore[assignment]

    def __init__(self, config: Config):
        super().__init__()
        self.attention = config.attention.build()
        self.feed_forward = config.feed_forward.build()
        self.attention_norm = config.attention_norm.build()
        self.post_attention_norm = config.post_attention_norm.build()
        self.ffn_norm = config.ffn_norm.build()
        self.post_ffn_norm = config.post_ffn_norm.build()

    def forward(
        self,
        x: torch.Tensor,
        attention_masks: AttentionMasksType | None,
        positions: torch.Tensor | None = None,
        segment_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        attn_out = self.attention(self.attention_norm(x), attention_masks, positions, segment_ids)
        h = x + self.post_attention_norm(attn_out)
        ffn_out = self.feed_forward(self.ffn_norm(h))
        return h + self.post_ffn_norm(ffn_out)


class Gemma3Model(Decoder):
    """Native TorchTitan Decoder for Google Gemma 3 (1B / 4B text)."""

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        dim: int = 1152
        vocab_size: int = 262144
        norm: Gemma3RMSNorm.Config  # type: ignore[assignment]

        def get_nparams_and_flops(self, model: nn.Module, seq_len: int) -> tuple[int, int]:
            nparams, active_nparams = get_nparams_and_active_nparams(model)
            first_attn = self.first_attention
            assert first_attn is not None
            head_dim = first_attn.head_dim or (self.dim // first_attn.n_heads)
            attn_flops = 0
            for layer in self.layers:
                win = getattr(layer.attention.inner_attention, "window_size", (-1, 0))
                sw = win[0] if isinstance(win, tuple) and win[0] > 0 else None
                attn_flops += quadratic_attention_flops_per_token(
                    num_heads=layer.attention.n_heads,
                    qk_head_dim=head_dim,
                    v_head_dim=head_dim,
                    seq_len=seq_len,
                    sliding_window_size=sw,
                )
            return nparams, int(6 * active_nparams + attn_flops)

    def forward(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor | None = None,
        attention_masks: AttentionMasksType | None = None,
    ) -> torch.Tensor:
        if self.tok_embeddings is not None:
            h = self.tok_embeddings(tokens)
            # Gemma 3 scales token embeddings by sqrt(hidden_size) cast to h.dtype
            normalizer = torch.tensor(math.sqrt(self.config.dim), dtype=h.dtype, device=h.device)
            h = h * normalizer
        else:
            h = tokens

        segment_ids = segment_ids_from_positions(positions) if positions is not None else None
        for layer in self.layers.values():
            h = layer(h, attention_masks, positions, segment_ids)

        h = self.norm(h) if self.norm is not None else h
        if self._skip_lm_head:
            return h
        return self.lm_head(h) if self.lm_head is not None else h


# ---------------------------------------------------------------------------
# 2. Hugging Face StateDictAdapter (1:1 parity with HF & vLLM-TorchTPU)
# ---------------------------------------------------------------------------


class Gemma3StateDictAdapter(BaseStateDictAdapter):
    """Bidirectional HF <-> TorchTitan state_dict adapter for Gemma 3."""

    def __init__(self, model_config: Gemma3Model.Config, hf_assets_path: str | None):
        self.model_config = model_config
        self.hf_assets_path = hf_assets_path
        self.fqn_to_index_mapping = None

        self.from_hf_map: dict[str, str | None] = {
            "model.embed_tokens.weight": "tok_embeddings.weight",
            "model.layers.{}.self_attn.q_proj.weight": "layers.{}.attention.qkv_linear.wq.weight",
            "model.layers.{}.self_attn.k_proj.weight": "layers.{}.attention.qkv_linear.wk.weight",
            "model.layers.{}.self_attn.v_proj.weight": "layers.{}.attention.qkv_linear.wv.weight",
            "model.layers.{}.self_attn.o_proj.weight": "layers.{}.attention.wo.weight",
            "model.layers.{}.self_attn.q_norm.weight": "layers.{}.attention.q_norm.weight",
            "model.layers.{}.self_attn.k_norm.weight": "layers.{}.attention.k_norm.weight",
            "model.layers.{}.mlp.gate_proj.weight": "layers.{}.feed_forward.w1.weight",
            "model.layers.{}.mlp.up_proj.weight": "layers.{}.feed_forward.w3.weight",
            "model.layers.{}.mlp.down_proj.weight": "layers.{}.feed_forward.w2.weight",
            "model.layers.{}.input_layernorm.weight": "layers.{}.attention_norm.weight",
            "model.layers.{}.post_attention_layernorm.weight": "layers.{}.post_attention_norm.weight",
            "model.layers.{}.pre_feedforward_layernorm.weight": "layers.{}.ffn_norm.weight",
            "model.layers.{}.post_feedforward_layernorm.weight": "layers.{}.post_ffn_norm.weight",
            "model.norm.weight": "norm.weight",
            "lm_head.weight": "lm_head.weight",
        }
        self._to_hf_map: dict[str, str] = {v: k for k, v in self.from_hf_map.items() if v is not None}

    @staticmethod
    def _match_and_rewrite(key: str, mapping: dict[str, str | None]) -> str | None:
        if key in mapping:
            return mapping[key]
        m = re.search(r"layers\.(\d+)\.", key)
        if m:
            layer_id = m.group(1)
            abstract_key = re.sub(r"layers\.\d+\.", "layers.{}.", key, count=1)
            if abstract_key in mapping:
                target = mapping[abstract_key]
                return None if target is None else target.format(layer_id)
        return None

    def from_hf(self, hf_state_dict: dict[str, Any]) -> dict[str, Any]:
        state_dict: dict[str, Any] = {}
        for key, value in hf_state_dict.items():
            # Support multimodal Gemma-3-4B checkpoints if language_model prefix is present
            clean_key = key.removeprefix("language_model.")
            new_key = self._match_and_rewrite(clean_key, self.from_hf_map)
            if new_key is not None:
                state_dict[new_key] = value

        # Gemma 3 ties lm_head.weight to model.embed_tokens.weight (absent from safetensors)
        if self.model_config.enable_weight_tying and "tok_embeddings.weight" in state_dict:
            if "lm_head.weight" not in state_dict:
                state_dict["lm_head.weight"] = state_dict["tok_embeddings.weight"]
        return state_dict

    def to_hf(self, state_dict: dict[str, Any]) -> dict[str, Any]:
        hf_state_dict: dict[str, Any] = {}
        for key, value in state_dict.items():
            new_key = self._match_and_rewrite(key, self._to_hf_map)
            if new_key is not None:
                # Avoid duplicate tied lm_head key if embed_tokens already mapped;
                # verl_hardware_plugin adds lm_head.weight back for vLLM if needed.
                if new_key == "lm_head.weight" and self.model_config.enable_weight_tying:
                    if "tok_embeddings.weight" in state_dict:
                        continue
                hf_state_dict[new_key] = value
        return hf_state_dict

    def get_hf_storage_reader(
        self, path: str, from_quantized: bool = False
    ) -> HuggingFaceStorageReader:
        _ = from_quantized
        return HuggingFaceStorageReader(path)


# ---------------------------------------------------------------------------
# 3. Model Configs, Registry & TPU Parallelization
# ---------------------------------------------------------------------------


def _build_gemma3_config(
    *,
    dim: int,
    n_layers: int,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    hidden_dim: int,
    vocab_size: int = 262144,
    sliding_window: int = 512,
    sliding_window_pattern: int = 6,
    rope_local_theta: float = 10_000.0,
    rope_global_theta: float = 1_000_000.0,
    eps: float = 1e-6,
    seq_len: int = 2048,
) -> Gemma3Model.Config:
    layers: list[Gemma3TransformerBlock.Config] = []
    for layer_idx in range(n_layers):
        is_global = ((layer_idx + 1) % sliding_window_pattern) == 0
        theta = rope_global_theta if is_global else rope_local_theta
        window_size = (-1, 0) if is_global else (sliding_window, 0)

        qkv_cfg = QKVLinear.Config(
            head_dim=head_dim,
            wq=Linear.Config(in_features=dim, out_features=n_heads * head_dim, bias=False, param_init=_LINEAR_INIT),
            wkv=Linear.Config(in_features=dim, out_features=n_kv_heads * head_dim, bias=False, param_init=_LINEAR_INIT),
        )
        attn_cfg = GQAttention.Config(
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            dim=dim,
            qkv_linear=qkv_cfg,
            wo=Linear.Config(in_features=n_heads * head_dim, out_features=dim, bias=False, param_init=_LINEAR_INIT),
            qk_norm=Gemma3RMSNorm.Config(normalized_shape=head_dim, eps=eps),
            inner_attention=VarlenInnerAttention.Config(window_size=window_size),
            rope=CosSinRoPE.Config(dim=head_dim, max_context_length=max(seq_len, 4096), theta=theta),
        )
        ffn_cfg = Gemma3FeedForward.Config(
            w1=Linear.Config(in_features=dim, out_features=hidden_dim, bias=False, param_init=_LINEAR_INIT),
            w2=Linear.Config(in_features=hidden_dim, out_features=dim, bias=False, param_init=_LINEAR_INIT),
            w3=Linear.Config(in_features=dim, out_features=hidden_dim, bias=False, param_init=_LINEAR_INIT),
        )
        layers.append(
            Gemma3TransformerBlock.Config(
                attention=attn_cfg,
                feed_forward=ffn_cfg,
                attention_norm=Gemma3RMSNorm.Config(normalized_shape=dim, eps=eps),
                post_attention_norm=Gemma3RMSNorm.Config(normalized_shape=dim, eps=eps),
                ffn_norm=Gemma3RMSNorm.Config(normalized_shape=dim, eps=eps),
                post_ffn_norm=Gemma3RMSNorm.Config(normalized_shape=dim, eps=eps),
            )
        )

    return Gemma3Model.Config(
        dim=dim,
        vocab_size=vocab_size,
        enable_weight_tying=True,
        tok_embeddings=Embedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            param_init=_EMBEDDING_SKIP_INIT,
        ),
        layers=layers,
        norm=Gemma3RMSNorm.Config(normalized_shape=dim, eps=eps),
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab_size,
            bias=False,
            param_init=_EMBEDDING_INIT,
        ),
    )


# Flavor dict discovered by verl_hardware_plugin.derive_torchtitan_name_and_flavor()
gemma3_configs: dict[str, dict[str, Any]] = {
    "1b": {
        "dim": 1152,
        "n_layers": 26,
        "n_heads": 4,
        "n_kv_heads": 1,
        "head_dim": 256,
        "hidden_dim": 6912,
        "vocab_size": 262144,
        "sliding_window": 512,
        "sliding_window_pattern": 6,
    },
    "4b": {
        "dim": 2560,
        "n_layers": 34,
        "n_heads": 8,
        "n_kv_heads": 4,
        "head_dim": 256,
        "hidden_dim": 10240,
        "vocab_size": 262208,
        "sliding_window": 1024,
        "sliding_window_pattern": 6,
    },
}


def parallelize_gemma3(
    model: nn.Module,
    *,
    parallel_dims: Any,
    training: Any,
    parallelism: Any,
    compile_config: Any,
    ac_config: Any,
    dump_folder: str = "",
    skip_dp: bool = False,
    **kwargs: Any,
) -> nn.Module:
    """Apply TPU activation checkpointing, per-block torch.compile, and SimpleFSDP."""
    _ = (skip_dp, kwargs)
    from torchtitan.distributed.compile import apply_compile
    from torchtitan.experiments.graph_trainer.common_utils import apply_simple_fsdp
    from torchtitan.experiments.tpu.graph_trainer.simple_fsdp import (
        install_tpu_replicate_computation,
    )
    from torchtitan.experiments.tpu.spmd_utils import apply_spmd_safe

    if getattr(compile_config, "enable", False) and hasattr(model, "layers"):
        for layer in model.layers.values():
            apply_spmd_safe(layer)

    if ac_config is not None:
        ac_config.build(dump_folder=dump_folder).apply(model)

    if getattr(compile_config, "enable", False) and "model" in getattr(compile_config, "components", ("model",)):
        apply_compile(
            model,
            compile_config=compile_config,
            parallel_dims=parallel_dims,
        )

    if getattr(parallelism, "use_simple_fsdp", False):
        model = apply_simple_fsdp(model, parallel_dims=parallel_dims, training=training)
        install_tpu_replicate_computation(model)

    return model


def model_registry(
    flavor: str,
    *,
    attn_backend: str = "varlen",
    seq_len: int = 2048,
    **kwargs: Any,
) -> ModelSpec:
    _ = (attn_backend, kwargs)
    spec_kwargs = gemma3_configs[flavor]
    model_cfg = _build_gemma3_config(seq_len=seq_len, **spec_kwargs)
    return ModelSpec(
        name="gemma3",
        flavor=flavor,
        model=model_cfg,
        max_context_length=seq_len,
        parallelize_fn=parallelize_gemma3,
        pipelining_fn=pipeline_llm,
        post_optimizer_build_fn=None,
        state_dict_adapter=Gemma3StateDictAdapter,
    )


# ---------------------------------------------------------------------------
# 4. Auto-register Gemma 3 with verl-hardware-plugin on import
# ---------------------------------------------------------------------------


def register_gemma3_tpu() -> None:
    """Register ``gemma3_text`` / ``gemma3`` into ``verl_hardware_plugin`` TPU tables."""
    try:
        from verl_hardware_plugin.accelerators.tpu.engines import tpu_utils

        tpu_utils._HF_MODEL_TYPE_TO_TORCHTITAN_NAME["gemma3_text"] = "gemma3"
        tpu_utils._HF_MODEL_TYPE_TO_TORCHTITAN_NAME["gemma3"] = "gemma3"
        tpu_utils._TORCHTITAN_MODEL_MODULES["gemma3"] = "plugins.gemma3_torchtitan_tpu"
        tpu_utils._TPU_SIMPLE_FSDP_RECIPES["gemma3"] = (
            "plugins.gemma3_torchtitan_tpu",
            "parallelize_gemma3",
        )
        logger.info("Registered native Gemma 3 TorchTitan TPU model plugin.")
    except Exception as exc:
        logger.debug("Skipping verl_hardware_plugin Gemma 3 registration: %s", exc)


register_gemma3_tpu()
