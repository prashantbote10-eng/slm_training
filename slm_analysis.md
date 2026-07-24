# SmolLM2 ~50M Pretraining — Full Technical Analysis

A complete breakdown of every technique, hyperparameter, architecture choice, and number used across the project.

---

## 1. Model Architecture

**Style**: LlamaForCausalLM (decoder-only Transformer), following the SmolLM2 design.

### Dimensions

| Component | Value | Notes |
|-----------|-------|-------|
| Total Parameters | ~50M | Trainable |
| Vocabulary Size | **49,152** | SmolLM2-135M tokenizer |
| Hidden Size (d_model) | **384** | Reduced from SmolLM2-135M's 576 |
| Number of Layers | **20** | Transformer blocks; reduced from 22 |
| Attention Heads (Q) | **6** | Query heads |
| KV Heads | **2** | Key/Value heads (GQA ratio = 3:1) |
| Head Dimension | **64** | = 384 / 6 |
| FFN Intermediate Size | **1024** | SwiGLU hidden dim; reduced from 1536 |
| Context Length | **2048** tokens | max_position_embeddings |

### Key Architectural Techniques

| Technique | Details |
|-----------|---------|
| **Grouped Query Attention (GQA)** | 6 Q heads → 2 KV heads (3:1 ratio). Reduces KV-cache memory vs full MHA |
| **RoPE** (Rotary Position Embeddings) | Applied to Q & K before attention. θ (base) = **100,000** |
| **SwiGLU FFN** | `down_proj(SiLU(gate_proj(x)) × up_proj(x))`. No bias in any projection |
| **RMSNorm** | Pre-norm applied before both attention and FFN in each block. eps = **1e-5** |
| **Pre-Norm Architecture** | Norm applied *before* sublayer (not after), like LLaMA |
| **Flash Attention** | Via `F.scaled_dot_product_attention(..., is_causal=True)`. Zero dropout |
| **Weight Tying** | `lm_head.weight = embed_tokens.weight`. Saves ~19M parameters |
| **Causal Masking** | Autoregressive, left-to-right only |
| **No Biases** | All linear projections (Q, K, V, O, gate, up, down) are `bias=False` |

### Weight Initialization

| Parameter | Value |
|-----------|-------|
| `initializer_range` | **0.051** (~1/√384) |
| Linear weights | Normal(mean=0, std=0.051) |
| Embedding weights | Normal(mean=0, std=0.051) |
| Biases | Zero-initialized (none used in practice) |

---

## 2. Tokenizer

| Property | Value |
|----------|-------|
| Source | `HuggingFaceTB/SmolLM2-135M` |
| Type | BPE (Byte Pair Encoding) |
| Vocab Size | **49,152** |
| Pad Token | Set to EOS token (if none exists) |
| Special Tokens | BOS = token_id **0**, EOS = token_id **0** |
| Sequence Length | **2048** tokens per chunk |

---

## 3. Training Hyperparameters

### Optimizer

| Parameter | Value |
|-----------|-------|
| Optimizer | **AdamW** |
| Peak LR | **1e-3** (1e-4 to 1e-3 range typical; higher for small models) |
| Min LR | **1e-4** |
| β1 | **0.9** |
| β2 | **0.95** |
| Weight Decay | **0.1** (on 2D+ params only — matrices & embeddings) |
| Gradient Clip | **1.0** (max grad norm) |
| Fused Kernel | `fused=True` on CUDA (PyTorch ≥ 2.0) — ~20% speedup |
| No Decay Params | 1D params: biases, RMSNorm scales |

### LR Schedule

| Phase | Behavior |
|-------|---------|
| **Warmup** | Linear 0 → 1e-3 over **1,000 steps** |
| **Decay** | Cosine annealing from 1e-3 → 1e-4 |
| **After max_steps** | Constant at min_lr (1e-4) |

### Batch & Tokens

| Parameter | Value |
|-----------|-------|
| Global Batch Size | **262,144 tokens** per optimizer step (~256K) |
| Micro Batch Size | **16** sequences (GPU default) |
| Sequence Length | **2,048** tokens |
| Tokens per Micro Step | 16 × 2048 = **32,768 tokens** |
| Gradient Accumulation | 262144 / 32768 = **8 steps** per optimizer update |
| Total Training Steps | **40,000** |
| Total Tokens Seen | 40,000 × 262,144 ≈ **~10.5 Billion tokens** |

### Training Schedule & Logging

| Parameter | Value |
|-----------|-------|
| Eval Interval | Every **500** steps |
| Eval Batches | **50** batches per evaluation |
| Save Interval | Every **500** steps |
| Log Interval | Every **10** steps |

---

## 4. Data Pipeline

### Datasets

| Dataset | Source | Mix Ratio |
|---------|--------|-----------|
| **FineWeb-Edu** `sample-10BT` | `HuggingFaceFW/fineweb-edu` | **70%** |
| **Cosmopedia** `web_samples_v1` | `HuggingFaceTB/cosmopedia` | **30%** |

### Data Techniques

| Technique | Details |
|-----------|---------|
| **Streaming** | Loaded in streaming mode — zero disk storage needed |
| **Shuffle Buffer** | `buffer_size=1000`, `seed=42` for both datasets |
| **Manual Interleaving** | Custom Python-level random interleaver (fw_prob=0.70). Avoids HF's multithreaded `interleave_datasets` which causes errors on Windows |
| **Token Packing** | Documents tokenized back-to-back, then sliced into 2049-token chunks (2048 input + 1 target) |
| **EOS Appended** | `eos_token_id` appended after every document |
| **Validation Set** | FineWeb-Edu only, different shuffle seed (`seed=9999`) |
| **Infinite Streaming** | When iterator exhausted, new one is created with random seed → effectively infinite data |
| **No `add_special_tokens`** | Documents tokenized with `add_special_tokens=False` (EOS added manually) |

---

## 5. Mixed Precision & Hardware

| Feature | Value |
|---------|-------|
| Training Dtype | **bfloat16** (GPU) / float32 (CPU fallback) |
| Autocast | `torch.autocast(device_type, dtype=bfloat16)` |
| TF32 | Enabled on Ampere+ GPUs (`allow_tf32=True` for matmul and cuDNN) |
| torch.compile | Enabled on CUDA (`torch.compile(model)`) |
| DataLoader Workers | 1 on GPU, 0 on CPU (avoids Windows MemoryError) |
| Pin Memory | `True` on GPU, `False` on CPU |

> **Note**: RMSNorm computes in float32 internally regardless of amp dtype, then casts back — standard stability trick.

---

## 6. Inference / Decoding

| Parameter | Default |
|-----------|---------|
| Temperature | **0.8** |
| Top-k | **50** |
| Top-p (nucleus) | **0.95** |
| Max new tokens | **100** |
| Greedy mode | `temperature=0.0` uses `argmax` |
| EOS stop | Generation stops on EOS token |
| Context window | Cropped to `max_position_embeddings=2048` |

**Decoding order**: temperature scaling → top-k filter → top-p (nucleus) filter → softmax → multinomial sample.

---

## 7. Checkpointing & Resilience

| Feature | Details |
|---------|---------|
| Save format | `.pt` via `torch.save` |
| Save contents | model state, optimizer state, step, val_loss, model_config, train_config |
| Latest checkpoint | `ckpt_latest.pt` (always overwritten) |
| Numbered checkpoints | `ckpt_step_{N}.pt` saved every 500 steps |
| Resume | `--resume` flag loads `ckpt_latest.pt` and continues from saved step |
| **SIGTERM handler** | Catches cloud shutdown signal and saves emergency checkpoint (`ckpt_emergency.pt`) before exit |
| Compiled model unwrap | `model._orig_mod` used to access weights when `torch.compile` is active |

---

## 8. Engineering & Miscellaneous

| Feature | Details |
|---------|---------|
| Loss Function | Cross-entropy on all tokens (`ignore_index=-1`) |
| Loss Scaling | Loss divided by `gradient_accumulation_steps` before backward |
| `zero_grad(set_to_none=True)` | More memory-efficient than zeroing tensors |
| `os._exit(0)` at end | Bypasses HF streaming thread cleanup (avoids WinError 10038 on Windows) |
| HF timeout | `HF_HUB_DOWNLOAD_TIMEOUT=60s` |
| CPU smoke test | bs=2, global_bs=4096, 5 steps, float32, no compile |

---

## 9. Numbers At a Glance (Quick Reference)

```
Parameters:         ~50M
Vocab:              49,152
Layers:             20
Hidden dim:         384
Q heads / KV heads: 6 / 2  (GQA 3:1)
Head dim:           64
FFN dim:            1024
Context:            2048 tokens
RoPE theta:         100,000
RMSNorm eps:        1e-5
Init std:           0.051

LR:                 1e-3  →  1e-4 (cosine)
Warmup:             1,000 steps
Total steps:        40,000
Total tokens:       ~10.5B
Global batch:       262,144 tokens
Micro batch:        16 sequences
Grad accum:         8
Grad clip:          1.0
β1/β2:              0.9 / 0.95
Weight decay:       0.1

Data mix:           FineWeb-Edu 70% + Cosmopedia 30%
Shuffle buffer:     1,000 examples
Eval every:         500 steps  (50 batches)
Save every:         500 steps
```
