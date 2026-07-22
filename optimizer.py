"""
optimizer.py — AdamW optimizer setup and cosine LR schedule with warmup.
"""

import math
import torch
import torch.nn as nn


def configure_optimizer(
    model: nn.Module,
    weight_decay: float,
    learning_rate: float,
    betas: tuple[float, float],
    device_type: str,
) -> torch.optim.Optimizer:
    """
    Create AdamW optimizer with weight decay only on 2D+ parameters
    (linear weights, embeddings). Biases and LayerNorm params get no decay.
    Uses fused kernel on CUDA for speed.
    """
    param_dict = {pn: p for pn, p in model.named_parameters() if p.requires_grad}

    # 2D+ params (matrices) get weight decay; 1D params (biases, norms) don't
    decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
    nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]

    optim_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]

    num_decay = sum(p.numel() for p in decay_params)
    num_nodecay = sum(p.numel() for p in nodecay_params)
    print(f"Optimizer: {num_decay:,} params with decay, {num_nodecay:,} without decay")

    # Use fused AdamW on CUDA for ~20% speedup.
    # IMPORTANT: fused=True is NOT supported on CPU — only pass it when on CUDA
    # and when the installed PyTorch version supports it (>=2.0).
    import inspect
    use_fused = (
        device_type == "cuda"
        and hasattr(torch.optim, "AdamW")
        and "fused" in inspect.signature(torch.optim.AdamW).parameters
    )
    extra_kwargs = {"fused": True} if use_fused else {}
    optimizer = torch.optim.AdamW(
        optim_groups, lr=learning_rate, betas=betas, **extra_kwargs
    )
    if use_fused:
        print("  Using fused AdamW (CUDA kernel)")
    return optimizer


def get_lr(
    step: int,
    warmup_steps: int,
    max_steps: int,
    max_lr: float,
    min_lr: float,
) -> float:
    """
    Cosine annealing LR schedule with linear warmup.

    Phase 1: Linear warmup from 0 -> max_lr over warmup_steps.
    Phase 2: Cosine decay from max_lr -> min_lr until max_steps.
    Phase 3: Constant min_lr after max_steps.
    """
    # Linear warmup
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps

    # After decay is complete
    if step > max_steps:
        return min_lr

    # Cosine decay
    decay_ratio = (step - warmup_steps) / (max_steps - warmup_steps)
    assert 0.0 <= decay_ratio <= 1.0
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)
