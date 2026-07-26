"""
sft_config.py — Configuration for SmolLM2 ~50M Supervised Fine-Tuning.

Hyperparameters are calibrated for fine-tuning a pretrained 50M model.
All values can be overridden via CLI in sft_train.py.
"""

from dataclasses import dataclass, field


@dataclass
class SFTConfig:
    # -- Device / Environment --
    device: str = "auto"                    # "auto" | "cuda" | "cpu"
    compile_model: bool = False             # torch.compile (set False on CPU/Windows)
    dtype: str = "bfloat16"                 # "bfloat16" | "float16" | "float32"

    # -- Pretrained checkpoint --
    pretrained_ckpt: str = "out_smollm2_50m/ckpt_latest.pt"   # Path to pretrained model

    # -- Output / Checkpointing --
    out_dir: str = "out_smollm2_50m_sft"
    resume: bool = False                    # Resume SFT from sft_ckpt_latest.pt

    # -- Data --
    max_seq_len: int = 2048                 # Must match pretrained model

    # -- Dataset mix weights (must sum to ~1.0) --
    smoltalk_weight: float = 0.45           # General chat
    ultrachat_weight: float = 0.20          # Multi-turn dialogue
    alpaca_weight: float = 0.15             # Single-turn instructions
    code_weight: float = 0.10              # Python code generation
    math_weight: float = 0.10              # Math/reasoning

    # -- Batch sizes --
    global_batch_size: int = 65536          # Total tokens per optimizer step (~64K)
    micro_batch_size: int = 4               # Per-GPU batch (conversations are longer)

    # -- Training schedule --
    max_steps: int = 5000                   # ~3 epochs over mixed dataset
    num_epochs: int = 3                     # Used for auto-computing max_steps if needed

    # -- Optimizer (lower LR for fine-tuning) --
    learning_rate: float = 2e-5             # Peak LR (~50x lower than pretraining)
    min_lr: float = 2e-6                    # Minimum LR after cosine decay
    weight_decay: float = 0.01              # Lower than pretraining to avoid over-regularizing
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0                  # Max gradient norm

    # -- LR Schedule --
    warmup_steps: int = 100                 # Short warmup (model already initialized)

    # -- Evaluation --
    eval_interval: int = 250                # Evaluate more often to catch overfitting
    eval_steps: int = 30                    # Batches per evaluation

    # -- Checkpointing --
    save_interval: int = 500                # Save checkpoint every N steps

    # -- Logging --
    log_interval: int = 10                  # Print training stats every N steps

    # -- System prompt for chat template --
    system_prompt: str = "You are a helpful AI assistant."

    # -- Computed (set in __post_init__) --
    gradient_accumulation_steps: int = field(init=False)

    def __post_init__(self):
        tokens_per_micro_step = self.micro_batch_size * self.max_seq_len
        self.gradient_accumulation_steps = max(1, self.global_batch_size // tokens_per_micro_step)
