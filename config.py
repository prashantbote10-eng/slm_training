"""
config.py — Central configuration for SmolLM2 ~50M pretraining.

All hyperparameters are in one place. Modify defaults here or override via CLI in train.py.
"""

from dataclasses import dataclass, field


# ----------------------------------------------
# Model Architecture (SmolLM2 / LlamaForCausalLM)
# ----------------------------------------------
@dataclass
class ModelConfig:
    # Vocabulary
    vocab_size: int = 49152

    # Transformer dimensions
    hidden_size: int = 384                  # Width (reduced from 576)
    num_hidden_layers: int = 20             # Depth (reduced from 22)
    num_attention_heads: int = 6            # Q heads (reduced from 9)
    num_key_value_heads: int = 2            # KV heads (GQA ratio 3:1)
    intermediate_size: int = 1024           # SwiGLU FFN hidden dim (reduced from 1536)

    # Positional encoding
    max_position_embeddings: int = 2048     # Context length
    rope_theta: float = 100000.0            # RoPE base frequency

    # Normalization
    rms_norm_eps: float = 1e-5

    # Weight tying
    tie_word_embeddings: bool = True

    # Initialization
    initializer_range: float = 0.051        # ~1/sqrt(384)

    # Special tokens
    bos_token_id: int = 0
    eos_token_id: int = 0


# ----------------------------------------------
# Training Hyperparameters
# ----------------------------------------------
@dataclass
class TrainConfig:
    # -- Device / Environment --
    device: str = "auto"                    # "auto" | "cuda" | "cpu"
    compile_model: bool = False             # torch.compile (set False on CPU, older GPUs, or Windows — Triton not supported)
    dtype: str = "bfloat16"                 # "bfloat16" | "float16" | "float32"

    # -- Output / Checkpointing --
    out_dir: str = "out_smollm2_50m"
    resume: bool = False                    # Resume from ckpt_latest.pt

    # -- Data --
    max_seq_len: int = 2048                 # Should match ModelConfig.max_position_embeddings

    # -- Batch sizes --
    global_batch_size: int = 262144         # Total tokens per optimizer step (~256K)
    micro_batch_size: int = 16              # Per-GPU batch (lower for small GPUs: 2-4)

    # -- Training schedule --
    max_steps: int = 40000                  # Total optimizer steps (~10.5B tokens)

    # -- Optimizer --
    learning_rate: float = 1e-3             # Peak LR (higher for smaller models)
    min_lr: float = 1e-4                    # Minimum LR after cosine decay
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0                  # Max gradient norm (0 = disabled)

    # -- LR Schedule --
    warmup_steps: int = 1000                # Linear warmup steps

    # -- Evaluation --
    eval_interval: int = 500                # Evaluate every N steps
    eval_steps: int = 50                    # Number of batches per evaluation

    # -- Checkpointing --
    save_interval: int = 500                # Save checkpoint every N steps

    # -- Logging --
    log_interval: int = 10                  # Print training stats every N steps

    # -- Computed (set in __post_init__) --
    gradient_accumulation_steps: int = field(init=False)

    def __post_init__(self):
        tokens_per_micro_step = self.micro_batch_size * self.max_seq_len
        self.gradient_accumulation_steps = max(1, self.global_batch_size // tokens_per_micro_step)
