"""Export a TorchTitan DCP checkpoint (`global_step_N/step-N`) to Hugging Face safetensors.

Supports both custom Gemma 3 (`plugins/gemma3_torchtitan_tpu.py`) and native
TorchTitan Qwen3 (`torchtitan.models.qwen3`, e.g., `Qwen3-4B` / `Qwen3-1.7B` / `Qwen3-0.6B`),
auto-detected from ``base_model_dir/config.json``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import save_file
from torch.distributed.checkpoint.filesystem import FileSystemReader

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _build_state_dict_adapter(base_model_dir: Path) -> tuple[object, bool]:
    cfg_json = json.loads((base_model_dir / "config.json").read_text(encoding="utf-8"))
    model_type = str(cfg_json.get("model_type", "gemma3")).lower()
    tie_embeddings = bool(cfg_json.get("tie_word_embeddings", True))

    if model_type == "qwen3":
        from torchtitan.models.qwen3 import Qwen3StateDictAdapter, model_registry

        hidden = int(cfg_json.get("hidden_size", 2560))
        if hidden >= 5120:
            flavor = "14B"
        elif hidden >= 4096:
            flavor = "8B"
        elif hidden >= 2560:
            flavor = "4B"
        elif hidden >= 2048:
            flavor = "1.7B"
        else:
            flavor = "0.6B"
        return Qwen3StateDictAdapter(model_registry(flavor).model, hf_assets_path=str(base_model_dir)), tie_embeddings

    from plugins.gemma3_torchtitan_tpu import (
        Gemma3StateDictAdapter,
        _build_gemma3_config,
        gemma3_configs,
    )

    model_cfg = _build_gemma3_config(**gemma3_configs["1b"])
    return Gemma3StateDictAdapter(model_cfg, hf_assets_path=str(base_model_dir)), tie_embeddings


def export_dcp_to_hf(dcp_dir: Path, base_model_dir: Path, output_dir: Path) -> None:
    reader = FileSystemReader(str(dcp_dir))
    metadata = reader.read_metadata()

    # Load ONLY model parameter tensors (skip optimizer / dataloader / lr_scheduler keys)
    model_prefixes = ("tok_embeddings.", "layers.", "norm.", "output.", "lm_head.")
    state_dict: dict[str, torch.Tensor] = {}
    for key, tensor_md in metadata.state_dict_metadata.items():
        if not key.startswith(model_prefixes):
            continue
        if not hasattr(tensor_md, "size") or not hasattr(tensor_md, "properties"):
            continue
        state_dict[key] = torch.empty(tensor_md.size, dtype=tensor_md.properties.dtype)

    if not state_dict:
        raise RuntimeError(f"No TorchTitan model tensors found in {dcp_dir}")

    print(f"Loading {len(state_dict)} TorchTitan tensors from {dcp_dir} ...")
    dcp.load(state_dict=state_dict, storage_reader=reader, no_dist=True)

    adapter, tie_embeddings = _build_state_dict_adapter(base_model_dir)
    hf_sd = adapter.to_hf(state_dict)

    clean_sd: dict[str, torch.Tensor] = {}
    for k, v in hf_sd.items():
        if tie_embeddings and k == "lm_head.weight" and "model.embed_tokens.weight" in hf_sd:
            continue
        clean_sd[k] = v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()

    index_path = base_model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        expected_keys = set(json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {}).keys())
        missing_keys = sorted(expected_keys - set(clean_sd.keys()))
        if missing_keys:
            raise RuntimeError(f"Export missing {len(missing_keys)} base HF keys, e.g. {missing_keys[:5]}")

    output_dir.mkdir(parents=True, exist_ok=True)
    safetensors_path = output_dir / "model.safetensors"
    save_file(clean_sd, str(safetensors_path), metadata={"format": "pt"})

    # Copy config, tokenizer, generation_config from base HF model directory
    for item in base_model_dir.iterdir():
        if item.is_file() and not item.name.endswith((".safetensors", ".bin", ".pt", ".index.json")):
            shutil.copy2(item, output_dir / item.name)

    print(f"Exported {len(clean_sd)} HF tensors ({safetensors_path.stat().st_size / 1e9:.2f} GB) -> {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert TorchTitan DCP checkpoint to HF safetensors")
    parser.add_argument("--dcp-dir", type=Path, required=True)
    parser.add_argument("--base-model-dir", "--base-model", dest="base_model_dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    export_dcp_to_hf(args.dcp_dir, args.base_model_dir, args.output_dir)


if __name__ == "__main__":
    main()
