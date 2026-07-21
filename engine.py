"""
engine.py — Training step and evaluation functions.

Handles gradient accumulation, mixed precision, and gradient clipping.
"""

import torch
from optimizer import get_lr


def train_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    data_iter,
    device: str,
    config,
    step: int,
) -> tuple[float, float]:
    """
    Perform one optimizer step with gradient accumulation.

    Returns:
        (loss, learning_rate) for this step.
    """
    model.train()

    # Set learning rate for this step
    lr = get_lr(step, config.warmup_steps, config.max_steps, config.learning_rate, config.min_lr)
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr

    optimizer.zero_grad(set_to_none=True)

    total_loss = 0.0
    device_type = "cuda" if "cuda" in device else "cpu"

    # Pick autocast dtype
    if config.dtype == "bfloat16":
        amp_dtype = torch.bfloat16
    elif config.dtype == "float16":
        amp_dtype = torch.float16
    else:
        amp_dtype = torch.float32

    for micro_step in range(config.gradient_accumulation_steps):
        batch = next(data_iter)
        x = batch[:, :-1].to(device, non_blocking=True)
        y = batch[:, 1:].to(device, non_blocking=True)

        with torch.autocast(device_type=device_type, dtype=amp_dtype, enabled=(amp_dtype != torch.float32)):
            logits, loss = model(x, y)
            loss = loss / config.gradient_accumulation_steps

        total_loss += loss.item()
        loss.backward()

    # Gradient clipping
    if config.grad_clip > 0.0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)

    optimizer.step()

    return total_loss, lr


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    dataloader,
    eval_steps: int,
    device: str,
    dtype: str = "bfloat16",
) -> float:
    """
    Run evaluation for eval_steps batches and return mean loss.
    """
    model.eval()
    losses = torch.zeros(eval_steps)
    device_type = "cuda" if "cuda" in device else "cpu"

    if dtype == "bfloat16":
        amp_dtype = torch.bfloat16
    elif dtype == "float16":
        amp_dtype = torch.float16
    else:
        amp_dtype = torch.float32

    data_iter = iter(dataloader)

    for k in range(eval_steps):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            batch = next(data_iter)

        x = batch[:, :-1].to(device, non_blocking=True)
        y = batch[:, 1:].to(device, non_blocking=True)

        with torch.autocast(device_type=device_type, dtype=amp_dtype, enabled=(amp_dtype != torch.float32)):
            _, loss = model(x, y)

        losses[k] = loss.item()

    model.train()
    return losses.mean().item()
