"""
train.py - Main training entrypoint for SmolLM2 ~50M pretraining.

Usage:
    # Lightning AI GPU (H100):
    python train.py

    # Custom settings:
    python train.py --device cuda --micro_batch_size 16 --max_steps 40000

    # Local laptop (CPU smoke test - fast, grad_accum=1):
    python train.py --device cpu --micro_batch_size 2 --global_batch_size 4096 --compile false --max_steps 5 --dtype float32 --eval_steps 2 --eval_interval 5 --save_interval 5 --log_interval 1 --out_dir test_run

    # Resume training:
    python train.py --resume
"""

import os
import sys
import time
import signal
import argparse
import torch

from config import ModelConfig, TrainConfig
from model import SmolLM2, count_parameters
from tokenizer_wrapper import TokenizerWrapper
from dataset import StreamingDataset
from dataloader import create_dataloader
from optimizer import configure_optimizer
from engine import train_step, evaluate
from checkpoint_manager import save_checkpoint, load_checkpoint


def parse_args() -> argparse.Namespace:
    """Parse CLI overrides for TrainConfig fields."""
    parser = argparse.ArgumentParser(description="SmolLM2 ~50M Pretraining")

    # Device / Environment
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cuda, cpu")
    parser.add_argument("--compile", type=str, default="auto",
                        help="torch.compile: true, false, auto (auto=True on CUDA only)")
    parser.add_argument("--dtype", type=str, default="bfloat16",
                        help="Training dtype: bfloat16, float16, float32")

    # Output
    parser.add_argument("--out_dir", type=str, default="out_smollm2_50m")
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint")

    # Training
    parser.add_argument("--micro_batch_size", type=int, default=16)
    parser.add_argument("--global_batch_size", type=int, default=None,
                        help="Total tokens per optimizer step. Default: 262144. "
                             "Set to micro_batch_size*seq_len (e.g. 4096 for bs=2) for CPU smoke tests (grad_accum=1).")
    parser.add_argument("--max_steps", type=int, default=40000)
    parser.add_argument("--learning_rate", type=float, default=1e-3)

    # Eval / Checkpoint
    parser.add_argument("--eval_interval", type=int, default=500)
    parser.add_argument("--eval_steps", type=int, default=50)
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
        compile_model = not on_cpu   # only compile on GPU
    else:
        compile_model = args.compile.lower() == "true"

    # -- Resolve dtype --
    dtype = args.dtype
    if on_cpu and dtype in ("bfloat16", "float16"):
        print(f"  ! Forcing dtype=float32 on CPU (was {dtype})")
        dtype = "float32"

    # -- Build configs --
    model_config = ModelConfig()
    train_config = TrainConfig(
        device=device,
        compile_model=compile_model,
        dtype=dtype,
        out_dir=args.out_dir,
        resume=args.resume,
        micro_batch_size=args.micro_batch_size,
        # Allow overriding global_batch_size for CPU smoke tests (grad_accum=1)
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
    print("SmolLM2 ~50M Pretraining")
    print("=" * 60)
    print(f"  Device:            {device}")
    print(f"  Dtype:             {dtype}")
    print(f"  Compile:           {compile_model}")
    print(f"  Output dir:        {train_config.out_dir}")
    print(f"  Micro batch size:  {train_config.micro_batch_size}")
    print(f"  Seq length:        {train_config.max_seq_len}")
    print(f"  Global batch size: {train_config.global_batch_size:,} tokens")
    print(f"  Grad accum steps:  {train_config.gradient_accumulation_steps}")
    print(f"  Max steps:         {train_config.max_steps:,}")
    print(f"  LR:                {train_config.learning_rate} -> {train_config.min_lr}")
    print(f"  Warmup steps:      {train_config.warmup_steps}")
    print("=" * 60)

    # -- Enable TF32 on Ampere+ GPUs --
    if device_type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # -- Tokenizer --
    print("\n[1/6] Loading tokenizer...")
    tokenizer = TokenizerWrapper(seq_len=train_config.max_seq_len)
    print(f"  Vocab size: {tokenizer.vocab_size}")

    # -- Dataset & DataLoaders --
    print("[2/6] Setting up streaming datasets...")
    streaming_dataset = StreamingDataset(tokenizer, seq_len=train_config.max_seq_len)
    # On CPU: no workers (avoids MemoryError), no pin_memory
    # On GPU: 1 worker (dataset.num_shards is 1) + pin_memory
    nw = 0 if on_cpu else 1
    pm = not on_cpu
    train_dl = create_dataloader(streaming_dataset, train_config.micro_batch_size,
                                  split="train", num_workers=nw, pin_memory=pm)
    val_dl = create_dataloader(streaming_dataset, train_config.micro_batch_size,
                                split="val", num_workers=nw, pin_memory=pm)
    train_iter = iter(train_dl)

    # -- Model --
    print("[3/6] Initializing model...")
    model = SmolLM2(model_config)
    num_params = count_parameters(model)
    print(f"  Parameters: {num_params:,} ({num_params / 1e6:.1f}M)")
    model.to(device)

    if compile_model:
        print("  Compiling model with torch.compile()...")
        model = torch.compile(model)

    # -- Optimizer --
    print("[4/6] Configuring optimizer...")
    optimizer = configure_optimizer(
        model,
        train_config.weight_decay,
        train_config.learning_rate,
        (train_config.beta1, train_config.beta2),
        device_type,
    )

    # -- Resume --
    step = 0
    best_val_loss = float("inf")
    if train_config.resume:
        print("[5/6] Resuming from checkpoint...")
        ckpt_path = os.path.join(train_config.out_dir, "ckpt_latest.pt")
        step, best_val_loss = load_checkpoint(ckpt_path, model, optimizer)
    else:
        print("[5/6] Starting fresh training (no resume)")

    # -- SIGTERM handler (Lightning AI sends this when credits expire) --
    # Saves an emergency checkpoint so you can resume from the last step.
    def _sigterm_handler(signum, frame):
        print("\n[!] SIGTERM received (credits expired / instance shutting down).")
        print("[!] Saving emergency checkpoint before exit...")
        try:
            emergency_path = os.path.join(train_config.out_dir, "ckpt_emergency.pt")
            save_checkpoint(
                train_config.out_dir, model, optimizer, step,
                best_val_loss, model_config, train_config,
            )
            # Also write a dedicated emergency file with the exact step
            torch.save({
                'model': (model._orig_mod if hasattr(model, '_orig_mod') else model).state_dict(),
                'optimizer': optimizer.state_dict(),
                'step': step,
                'val_loss': best_val_loss,
                'model_config': model_config,
                'train_config': train_config,
            }, emergency_path)
            print(f"[!] Emergency checkpoint saved at step {step} -> {emergency_path}")
        except Exception as e:
            print(f"[!] Emergency save failed: {e}")
        os._exit(0)

    signal.signal(signal.SIGTERM, _sigterm_handler)

    # -- Training Loop --
    print(f"\n[6/6] Training for {train_config.max_steps:,} steps...\n")

    while step < train_config.max_steps:

        # -- Evaluation (eval_interval, but not redundant with checkpoint) --
        if step % train_config.eval_interval == 0:
            val_loss = evaluate(model, val_dl, train_config.eval_steps, device, dtype)
            print(f"  -- Eval @ step {step:>6d} | val_loss = {val_loss:.4f} --")
            if val_loss < best_val_loss:
                best_val_loss = val_loss

            # -- Save checkpoint at eval points --
            if step > 0 and step % train_config.save_interval == 0:
                save_checkpoint(
                    train_config.out_dir, model, optimizer, step,
                    val_loss, model_config, train_config,
                )

        # -- Train step (time only the training, not eval) --
        t0 = time.time()
        try:
            loss, lr = train_step(model, optimizer, train_iter, device, train_config, step)
        except StopIteration:
            # Stream exhausted — recreate iterator (infinite training)
            train_iter = iter(train_dl)
            loss, lr = train_step(model, optimizer, train_iter, device, train_config, step)

        # -- Timing --
        if device_type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0

        # -- Logging --
        if step % train_config.log_interval == 0:
            tokens_per_sec = train_config.global_batch_size / dt if dt > 0 else 0
            print(
                f"  step {step:>6d} | loss {loss:.4f} | lr {lr:.2e} | "
                f"dt {dt * 1000:.0f}ms | tok/s {tokens_per_sec:,.0f}"
            )

        step += 1

    # -- Final save --
    print("\n" + "=" * 60)
    print("Training complete!")
    val_loss = evaluate(model, val_dl, train_config.eval_steps, device, dtype)
    save_checkpoint(
        train_config.out_dir, model, optimizer, step,
        val_loss, model_config, train_config,
    )
    print(f"  Final val_loss: {val_loss:.4f}")
    print(f"  Best val_loss:  {best_val_loss:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
    # Force-exit to bypass Python thread cleanup.
    # HuggingFace streaming datasets keep background network threads alive;
    # on Windows these throw WinError 10038 (socket op on non-socket) during
    # normal atexit/GC teardown. Training and checkpointing are fully complete
    # before this line, so skipping cleanup is safe. On Linux (Lightning AI)
    # this is a no-op equivalent — os._exit(0) exits cleanly on both.
    os._exit(0)
