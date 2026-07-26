"""
inference.py — Generate text from a saved SmolLM2 checkpoint.

Usage:
    python inference.py --prompt "The key to learning is" --ckpt out_smollm2_100m/ckpt_latest.pt
    python inference.py --prompt "Hello" --device cpu --max_tokens 50
    python inference.py --prompt "Science is" --temperature 0.8 --top_k 50
"""

import argparse
import torch
from model import SmolLM2
from config import ModelConfig
from tokenizer_wrapper import TokenizerWrapper


# ChatML special token IDs (from SmolLM2 tokenizer)
IM_START_ID = 1   # <|im_start|>
IM_END_ID = 2     # <|im_end|>


def _wrap_chat_prompt(prompt: str, tokenizer: TokenizerWrapper, system_prompt: str = "You are a helpful AI assistant.") -> list[int]:
    """Wrap a user prompt in ChatML format for SFT model inference."""
    # <|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n
    ids = []
    for role, content in [("system", system_prompt), ("user", prompt)]:
        header = tokenizer.encode(f"{role}\n", add_special_tokens=False)
        body = tokenizer.encode(content, add_special_tokens=False)
        newline = tokenizer.encode("\n", add_special_tokens=False)
        ids += [IM_START_ID] + header + body + [IM_END_ID] + newline
    # Start assistant turn
    assistant_header = tokenizer.encode("assistant\n", add_special_tokens=False)
    ids += [IM_START_ID] + assistant_header
    return ids


def generate(
    model: SmolLM2,
    tokenizer: TokenizerWrapper,
    prompt: str,
    max_new_tokens: int = 100,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    device: str = "cpu",
    chat_mode: bool = False,
) -> str:
    """Generate text from a prompt. Use chat_mode=True for SFT models."""
    model.eval()

    if chat_mode:
        token_ids = _wrap_chat_prompt(prompt, tokenizer)
    else:
        token_ids = tokenizer.encode(prompt, add_special_tokens=True)

    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    prompt_len = input_ids.shape[1]  # to extract only the response later

    max_seq_len = model.config.max_position_embeddings

    with torch.no_grad():
        for _ in range(max_new_tokens):
            # Crop to max context length
            context = input_ids[:, -max_seq_len:]
            logits, _ = model(context)
            logits = logits[:, -1, :]  # (batch=1, vocab_size)

            # Apply temperature
            if temperature != 1.0:
                logits = logits / temperature

            # Apply top-k filtering
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            # Apply top-p (nucleus) filtering
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
                sorted_indices_to_remove[:, 0] = False
                indices_to_remove = sorted_indices_to_remove.scatter(
                    1, sorted_indices, sorted_indices_to_remove
                )
                logits[indices_to_remove] = float("-inf")

            # Sample or greedy
            if temperature == 0.0:
                next_token = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                probs = torch.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            input_ids = torch.cat([input_ids, next_token], dim=1)

            # Stop on EOS or <|im_end|>
            tok_id = next_token.item()
            if tok_id == tokenizer.eos_token_id or tok_id == IM_END_ID:
                break

    if chat_mode:
        # Return only the assistant's response (after the prompt)
        response_ids = input_ids[0, prompt_len:]
        return tokenizer.decode(response_ids, skip_special_tokens=True)
    else:
        return tokenizer.decode(input_ids[0], skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser(description="Generate text from SmolLM2 checkpoint")
    parser.add_argument("--prompt", type=str, default="The most important thing in science is",
                        help="Prompt to start generation")
    parser.add_argument("--ckpt", type=str, default="out_smollm2_100m/ckpt_latest.pt",
                        help="Path to checkpoint file")
    parser.add_argument("--max_tokens", type=int, default=100, help="Max new tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature")
    parser.add_argument("--top_k", type=int, default=50, help="Top-k filtering (0 = disabled)")
    parser.add_argument("--top_p", type=float, default=0.95, help="Top-p / nucleus filtering")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cuda, cpu")
    args = parser.parse_args()

    # Resolve device
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    print(f"Loading checkpoint from {args.ckpt} ...")
    checkpoint = torch.load(args.ckpt, map_location=device, weights_only=False)

    # Reconstruct model config
    model_config = checkpoint["model_config"]
    if isinstance(model_config, dict):
        model_config = ModelConfig(**model_config)

    # Build and load model
    model = SmolLM2(model_config)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()

    # Load tokenizer
    tokenizer = TokenizerWrapper()

    print(f"Device: {device}")
    print(f"Prompt: {args.prompt}")
    print(f"Settings: temp={args.temperature}, top_k={args.top_k}, top_p={args.top_p}")
    print("-" * 60)

    output = generate(
        model, tokenizer, args.prompt,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        device=device,
    )

    print(output)
    print("-" * 60)


if __name__ == "__main__":
    main()
