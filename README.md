# SmolLM2 ~50M Pretraining from Scratch

A clean, minimal PyTorch implementation for pretraining a **50M parameter language model** from scratch, following the SmolLM2 architecture (LlamaForCausalLM style).

## Architecture

| Component | Value |
|-----------|-------|
| Parameters | ~50M |
| Hidden size | 384 |
| Layers | 20 |
| Attention heads | 6 (GQA: 2 KV heads) |
| Context length | 2048 tokens |
| Vocabulary | 49,152 (SmolLM2 tokenizer) |
| FFN | SwiGLU (intermediate: 1024) |
| Positional encoding | RoPE (θ=100,000) |

## Dataset

- **70%** FineWeb-Edu (sample-10BT) — high-quality educational web text
- **30%** Cosmopedia (web_samples_v1) — synthetic educational content
- Streamed directly from HuggingFace — no disk download required

## Project Structure

```
├── train.py              # Main training entrypoint
├── model.py              # SmolLM2 model (RMSNorm, RoPE, GQA, SwiGLU)
├── config.py             # ModelConfig + TrainConfig dataclasses
├── dataset.py            # Streaming data pipeline (FineWeb-Edu + Cosmopedia)
├── dataloader.py         # PyTorch IterableDataset wrapper
├── tokenizer_wrapper.py  # HuggingFace tokenizer wrapper
├── optimizer.py          # AdamW + cosine LR schedule with warmup
├── engine.py             # train_step + evaluate functions
├── checkpoint_manager.py # Save / load checkpoints
├── inference.py          # Text generation from checkpoint
└── requirements.txt      # Dependencies
```

## Quick Start

### Install dependencies
```bash
pip install -r requirements.txt
```

### CPU smoke test (local, ~2 min)
```bash
python train.py --device cpu --micro_batch_size 2 --global_batch_size 4096 \
  --compile false --max_steps 5 --dtype float32 \
  --eval_steps 2 --eval_interval 5 --save_interval 5 \
  --log_interval 1 --out_dir test_run
```

### GPU training (Lightning AI / Colab / any CUDA machine)
```bash
export HF_TOKEN="hf_your_token_here"   # optional but recommended
python train.py --device cuda --micro_batch_size 16 --max_steps 40000 --dtype bfloat16
```

### Resume training
```bash
python train.py --device cuda --micro_batch_size 16 --max_steps 40000 --dtype bfloat16 --resume
```

### Inference
```bash
python inference.py --ckpt out_smollm2_50m/ckpt_latest.pt --prompt "The key to learning" --max_tokens 100
```

## Training Hyperparameters

| Parameter | Value |
|-----------|-------|
| Global batch size | 262,144 tokens |
| Peak LR | 1e-3 |
| Min LR | 1e-4 |
| Warmup steps | 1,000 |
| LR schedule | Cosine decay |
| Weight decay | 0.1 |
| Grad clip | 1.0 |
| Optimizer | AdamW (fused on CUDA) |
| Dtype | bfloat16 (GPU) / float32 (CPU) |

## Features

- ✅ Streaming datasets — no disk space needed
- ✅ Mixed precision (bfloat16 / float16)
- ✅ Gradient accumulation
- ✅ torch.compile support
- ✅ Checkpoint save/resume
- ✅ SIGTERM handler — saves emergency checkpoint if cloud instance is killed
- ✅ Cosine LR schedule with linear warmup
- ✅ Grouped Query Attention (GQA)
- ✅ Flash Attention via `scaled_dot_product_attention`
