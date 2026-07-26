"""
sft_train.py — Main entrypoint for SmolLM2 ~50M Supervised Fine-Tuning.

Loads the pretrained checkpoint, fine-tunes on chat data, and saves SFT checkpoints.

Usage:
    # GPU (local or cloud):
    python sft_train.py

    # Resume SFT:
    python sft_train.py --resume

    # CPU smoke test:
    python sft_train.py --device cpu --micro_batch_size 1 --global_batch_size 2048 --compile false --max_steps 5 --dtype float32 --eval_steps 2 --eval_interval 5 --save_interval 5 --log_interval 1 --out_dir test_sft_run

    # Custom pretrained checkpoint:
    python sft_train.py --pretrained_ckpt out_smollm2_50m/ckpt_40000.pt
"""

import os
import sys
import time
import signal
import argparse
import torch

from config import ModelConfig
from sft_config import SFTConfig
from model import SmolLM2, count_parameters
from tokenizer_wrapper import TokenizerWrapper
from sft_dataset import SFTDataset, create_sft_dataloader
from optimizer import configure_optimizer
from sft_engine import sft_train_step, sft_evaluate
from checkpoint_manager import save_checkpoint, load_checkpoint


def parse_args() -> argparse.Namespace:
    """Parse CLI overrides for SFTConfig fields."""
    parser = argparse.ArgumentParser(description="SmolLM2 ~50M SFT")

    # Device / Environment
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cuda, cpu")
    parser.add_argument("--compile", type=str, default="auto",
                        help="torch.compile: true, false, auto (auto=True on CUDA only)")
    parser.add_argument("--dtype", type=str, default="bfloat16",
                        help="Training dtype: bfloat16, float16, float32")

    # Pretrained model
    parser.add_argument("--pretrained_ckpt", type=str, default="out_smollm2_50m/ckpt_latest.pt",
                        help="Path to pretrained checkpoint")

    # Output
    parser.add_argument("--out_dir", type=str, default="out_smollm2_50m_sft")
    parser.add_argument("--resume", action="store_true", help="Resume SFT from latest checkpoint")

    # Training
    parser.add_argument("--micro_batch_size", type=int, default=4)
    parser.add_argument("--global_batch_size", type=int, default=None,
                        help="Total tokens per optimizer step. Default: 65536.")
    parser.add_argument("--max_steps", type=int, default=5000)
    parser.add_argument("--learning_rate", type=float, default=2e-5)

    # Eval / Checkpoint
    parser.add_argument("--eval_interval", type=int, default=250)
    parser.add_argument("--eval_steps", type=int, default=30)
    parser.add_argument("--save_interval", type=int, default=500)
    parser.add_argument("--log_interval", type=int, default=10)

    return parser.parse_args()


def main():
    args = parse_args()

    # -- Resolve device --
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    device_type = "cuda" if "cuda" in device else "cpu"
    on_cpu = device_type == "cpu"

    # -- Resolve compile flag --
    if args.compile == "auto":
        compile_model = not on_cpu
    else:
        compile_model = args.compile.lower() == "true"

    # -- Resolve dtype --
    dtype = args.dtype
    if on_cpu and dtype in ("bfloat16", "float16"):
        print(f"  ! Forcing dtype=float32 on CPU (was {dtype})")
        dtype = "float32"

    # -- Build SFT config --
    sft_config = SFTConfig(
        device=device,
        compile_model=compile_model,
        dtype=dtype,
        pretrained_ckpt=args.pretrained_ckpt,
        out_dir=args.out_dir,
        resume=args.resume,
        micro_batch_size=args.micro_batch_size,
        **(dict(global_batch_size=args.global_batch_size) if args.global_batch_size else {}),
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        eval_interval=args.eval_interval,
        eval_steps=args.eval_steps,
        save_interval=args.save_interval,
        log_interval=args.log_interval,
    )

    # -- Print configuration --
    print("=" * 60)
    print("SmolLM2 ~50M — Supervised Fine-Tuning (SFT)")
    print("=" * 60)
    print(f"  Device:            {device}")
    print(f"  Dtype:             {dtype}")
    print(f"  Compile:           {compile_model}")
    print(f"  Pretrained ckpt:   {sft_config.pretrained_ckpt}")
    print(f"  Output dir:        {sft_config.out_dir}")
    print(f"  Micro batch size:  {sft_config.micro_batch_size}")
    print(f"  Seq length:        {sft_config.max_seq_len}")
    print(f"  Global batch size: {sft_config.global_batch_size:,} tokens")
    print(f"  Grad accum steps:  {sft_config.gradient_accumulation_steps}")
    print(f"  Max steps:         {sft_config.max_steps:,}")
    print(f"  LR:                {sft_config.learning_rate} -> {sft_config.min_lr}")
    print(f"  Warmup steps:      {sft_config.warmup_steps}")
    print(f"  Weight decay:      {sft_config.weight_decay}")
    print("=" * 60)

    # -- Enable TF32 on Ampere+ GPUs --
    if device_type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # -- Load pretrained model config and weights --
    print("\n[1/6] Loading pretrained model...")
    if sft_config.resume:
        # Resume from SFT checkpoint
        sft_ckpt_path = os.path.join(sft_config.out_dir, "ckpt_latest.pt")
        print(f"  Resuming SFT from: {sft_ckpt_path}")
        ckpt = torch.load(sft_ckpt_path, map_location="cpu", weights_only=False)
        model_config = ckpt["model_config"]
        if isinstance(model_config, dict):
            model_config = ModelConfig(**model_config)
    else:
        # Load pretrained checkpoint
        print(f"  Loading pretrained: {sft_config.pretrained_ckpt}")
        ckpt = torch.load(sft_config.pretrained_ckpt, map_location="cpu", weights_only=False)
        model_config = ckpt["model_config"]
        if isinstance(model_config, dict):
            model_config = ModelConfig(**model_config)

    # Build model
    model = SmolLM2(model_config)
    model.load_state_dict(ckpt["model"])
    num_params = count_parameters(model)
    print(f"  Parameters: {num_params:,} ({num_params / 1e6:.1f}M)")
    model.to(device)

    if compile_model:
        print("  Compiling model with torch.compile()...")
        model = torch.compile(model)

    # -- Tokenizer --
    print("[2/6] Loading tokenizer...")
    tokenizer = TokenizerWrapper(seq_len=sft_config.max_seq_len)
    print(f"  Vocab size: {tokenizer.vocab_size}")

    # -- SFT Dataset & DataLoaders --
    print("[3/6] Setting up SFT datasets...")
    sft_dataset = SFTDataset(tokenizer, sft_config)
    nw = 0 if on_cpu else 1
    pm = not on_cpu
    train_dl = create_sft_dataloader(sft_dataset, sft_config.micro_batch_size,
                                      split="train", num_workers=nw, pin_memory=pm)
    val_dl = create_sft_dataloader(sft_dataset, sft_config.micro_batch_size,
                                    split="val", num_workers=nw, pin_memory=pm)
    train_iter = iter(train_dl)

    # -- Optimizer (fresh optimizer for SFT — do NOT load pretrain optimizer state) --
    print("[4/6] Configuring optimizer...")
    optimizer = configure_optimizer(
        model,
        sft_config.weight_decay,
        sft_config.learning_rate,
        (sft_config.beta1, sft_config.beta2),
        device_type,
    )

    # -- Resume SFT state --
    step = 0
    best_val_loss = float("inf")
    if sft_config.resume:
        # Load optimizer state and step from SFT checkpoint
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        step = ckpt.get("step", 0)
        best_val_loss = ckpt.get("val_loss", float("inf"))
        print(f"  [OK] Resumed SFT from step {step} (val_loss={best_val_loss:.4f})")
    else:
        print("[5/6] Starting SFT from pretrained weights (fresh optimizer)")

    # -- SIGTERM handler --
    def _sigterm_handler(signum, frame):
        print("\n[!] SIGTERM received — saving emergency checkpoint...")
        try:
            save_checkpoint(
                sft_config.out_dir, model, optimizer, step,
                best_val_loss, model_config, sft_config,
            )
            print(f"[!] Emergency checkpoint saved at step {step}")
        except Exception as e:
            print(f"[!] Emergency save failed: {e}")
        os._exit(0)

    signal.signal(signal.SIGTERM, _sigterm_handler)

    # -- Training Loop --
    print(f"\n[6/6] SFT training for {sft_config.max_steps:,} steps...\n")

    while step < sft_config.max_steps:

        # -- Evaluation --
        if step % sft_config.eval_interval == 0:
            val_loss = sft_evaluate(model, val_dl, sft_config.eval_steps, device, dtype)
            print(f"  -- Eval @ step {step:>6d} | val_loss = {val_loss:.4f} --")
            if val_loss < best_val_loss:
                best_val_loss = val_loss

            # -- Save checkpoint at eval points --
            if step > 0 and step % sft_config.save_interval == 0:
                save_checkpoint(
                    sft_config.out_dir, model, optimizer, step,
                    val_loss, model_config, sft_config,
                )

        # -- Train step --
        t0 = time.time()
        try:
            loss, lr = sft_train_step(model, optimizer, train_iter, device, sft_config, step)
        except StopIteration:
            train_iter = iter(train_dl)
            loss, lr = sft_train_step(model, optimizer, train_iter, device, sft_config, step)

        # -- Timing --
        if device_type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0

        # -- Logging --
        if step % sft_config.log_interval == 0:
            tokens_per_sec = sft_config.global_batch_size / dt if dt > 0 else 0
            print(
                f"  step {step:>6d} | loss {loss:.4f} | lr {lr:.2e} | "
                f"dt {dt * 1000:.0f}ms | tok/s {tokens_per_sec:,.0f}"
            )

        step += 1

    # -- Final save --
    print("\n" + "=" * 60)
    print("SFT Training complete!")
    val_loss = sft_evaluate(model, val_dl, sft_config.eval_steps, device, dtype)
    save_checkpoint(
        sft_config.out_dir, model, optimizer, step,
        val_loss, model_config, sft_config,
    )
    print(f"  Final val_loss: {val_loss:.4f}")
    print(f"  Best val_loss:  {best_val_loss:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
    os._exit(0)
