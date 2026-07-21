"""
export_hf.py — Convert a SmolLM2 training checkpoint to HuggingFace format.

The exported model can be loaded with:
    AutoModelForCausalLM.from_pretrained("./exported_model")

Usage:
    python export_hf.py --ckpt out_smollm2_100m/ckpt_latest.pt --output_dir exported_smollm2_100m
"""

import os
import json
import argparse
import torch
from collections import OrderedDict

from config import ModelConfig
from model import SmolLM2
from tokenizer_wrapper import TokenizerWrapper


def map_weights_to_hf(state_dict: dict) -> OrderedDict:
    """
    Map our custom weight names to HuggingFace LlamaForCausalLM naming convention.

    Our format:          embed_tokens.weight, layers.0.self_attn.q_proj.weight, ...
    HF format:           model.embed_tokens.weight, model.layers.0.self_attn.q_proj.weight, ...
    """
    hf_state_dict = OrderedDict()

    for key, value in state_dict.items():
        if key == "lm_head.weight":
            hf_key = "lm_head.weight"
        elif key.startswith("embed_tokens."):
            hf_key = f"model.{key}"
        elif key.startswith("layers."):
            hf_key = f"model.{key}"
        elif key.startswith("norm."):
            hf_key = f"model.{key}"
        else:
            hf_key = key

        hf_state_dict[hf_key] = value

    return hf_state_dict


def create_hf_config(model_config: ModelConfig) -> dict:
    """Create a HuggingFace-compatible config.json."""
    return {
        "architectures": ["LlamaForCausalLM"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": model_config.bos_token_id,
        "eos_token_id": model_config.eos_token_id,
        "hidden_act": "silu",
        "hidden_size": model_config.hidden_size,
        "initializer_range": model_config.initializer_range,
        "intermediate_size": model_config.intermediate_size,
        "is_llama_config": True,
        "max_position_embeddings": model_config.max_position_embeddings,
        "model_type": "llama",
        "num_attention_heads": model_config.num_attention_heads,
        "num_hidden_layers": model_config.num_hidden_layers,
        "num_key_value_heads": model_config.num_key_value_heads,
        "pretraining_tp": 1,
        "rms_norm_eps": model_config.rms_norm_eps,
        "rope_interleaved": False,
        "rope_scaling": None,
        "rope_theta": model_config.rope_theta,
        "tie_word_embeddings": model_config.tie_word_embeddings,
        "torch_dtype": "bfloat16",
        "transformers_version": "4.40.1",
        "use_cache": True,
        "vocab_size": model_config.vocab_size,
    }


def export(ckpt_path: str, output_dir: str):
    """Export checkpoint to HuggingFace-compatible model directory."""
    print(f"Loading checkpoint from {ckpt_path} ...")
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    # Reconstruct model config
    model_config = checkpoint["model_config"]
    if isinstance(model_config, dict):
        model_config = ModelConfig(**model_config)

    # Map weights
    print("Mapping weights to HuggingFace format ...")
    hf_state_dict = map_weights_to_hf(checkpoint["model"])

    # Save model weights
    os.makedirs(output_dir, exist_ok=True)

    # Save as safetensors if available, otherwise as bin
    try:
        from safetensors.torch import save_file
        weights_path = os.path.join(output_dir, "model.safetensors")
        save_file(hf_state_dict, weights_path)
        print(f"  [OK] Weights saved (safetensors) -> {weights_path}")
    except ImportError:
        weights_path = os.path.join(output_dir, "pytorch_model.bin")
        torch.save(hf_state_dict, weights_path)
        print(f"  [OK] Weights saved (bin) -> {weights_path}")

    # Save config.json
    hf_config = create_hf_config(model_config)
    config_path = os.path.join(output_dir, "config.json")
    with open(config_path, "w") as f:
        json.dump(hf_config, f, indent=2)
    print(f"  [OK] Config saved -> {config_path}")

    # Copy tokenizer files
    print("Copying tokenizer files ...")
    tokenizer = TokenizerWrapper()
    tokenizer.tokenizer.save_pretrained(output_dir)
    print(f"  [OK] Tokenizer saved -> {output_dir}")

    # Verify the exported model loads
    print("\nVerifying export ...")
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        loaded_model = AutoModelForCausalLM.from_pretrained(output_dir)
        loaded_tokenizer = AutoTokenizer.from_pretrained(output_dir)
        num_params = sum(p.numel() for p in loaded_model.parameters())
        print(f"  [OK] Model loads successfully ({num_params:,} params)")
        print(f"  [OK] Tokenizer loads successfully (vocab={len(loaded_tokenizer)})")
    except Exception as e:
        print(f"  ! Verification failed: {e}")
        print("  The model files were still saved — you can debug from here.")

    print(f"\n✅ Export complete -> {output_dir}")
    print(f"   Load with: AutoModelForCausalLM.from_pretrained('{output_dir}')")


def main():
    parser = argparse.ArgumentParser(description="Export SmolLM2 checkpoint to HuggingFace format")
    parser.add_argument("--ckpt", type=str, default="out_smollm2_100m/ckpt_latest.pt",
                        help="Path to training checkpoint")
    parser.add_argument("--output_dir", type=str, default="exported_smollm2_100m",
                        help="Output directory for HuggingFace model")
    args = parser.parse_args()

    export(args.ckpt, args.output_dir)


if __name__ == "__main__":
    main()
