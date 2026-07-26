"""
modal_train.py - Run SmolLM2 ~50M pretraining on Modal cloud GPU.
Compatible with Modal 1.x

Setup (one-time):
    pip install modal
    python -m modal setup

Run fresh training:
    python -m modal run modal_train.py

Resume training:
    python -m modal run modal_train.py --resume

GPU options (change gpu= string in @app.function below):
    "h100"       # H100 80GB
    "a100-80gb"  # A100 80GB
    "a100-40gb"  # A100 40GB
    "t4"         # T4 16GB (cheapest)
"""

import modal

# -------------------------------------------------
# App & Volume
# -------------------------------------------------
app = modal.App("slm-train-smollm2")

# Persistent volume - checkpoints survive across runs
volume = modal.Volume.from_name("slm-checkpoints", create_if_missing=True)
CHECKPOINT_DIR = "/checkpoints/out_smollm2_50m"

# -------------------------------------------------
# Container Image  (Modal 1.x API: add_local_dir)
# -------------------------------------------------
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.4.0",
        "torchvision",
        "transformers>=4.40.0",
        "datasets>=2.19.0",
        "safetensors>=0.4.0",
        "huggingface_hub>=0.23.0",
        "tqdm>=4.66.0",
    )
    .add_local_dir(
        ".",                       # local project root
        remote_path="/app",        # destination inside container
        copy=True,                 # bake into image layer
        ignore=[
            "__pycache__",
            ".git",
            ".gitignore",
            "out_smollm2_50m",
            "test_run",
            "modal_train.py",
            "*.pt",
            "*.ckpt",
            "*.pth",
            "node_modules",
            ".agents",
            "index.html",
            "app.py",
            "*.md",
        ],
    )
)

# -------------------------------------------------
# Training Function
# -------------------------------------------------
@app.function(
    image=image,
    gpu="h100",                    # <- Change GPU here: "h100", "a100-80gb", "a100-40gb", "t4"
    timeout=60 * 60 * 12,          # 12-hour max timeout
    volumes={"/checkpoints": volume},
    # Uncomment if HuggingFace datasets require a token:
    # secrets=[modal.Secret.from_name("huggingface-secret")],
)
def train(resume: bool = False):
    import subprocess
    import sys
    import os

    os.chdir("/app")

    # GPU micro_batch_size presets:
    # H100 80GB -> 32 | A100 80GB -> 32 | A100 40GB -> 16 | T4 -> 4
    MICRO_BATCH = 32

    cmd = [
        sys.executable, "train.py",
        "--device",            "cuda",
        "--micro_batch_size",  str(MICRO_BATCH),
        "--global_batch_size", "262144",
        "--dtype",             "bfloat16",
        "--out_dir",           CHECKPOINT_DIR,
    ]

    if resume:
        cmd.append("--resume")

    print("=" * 60)
    print(f"Command: {' '.join(cmd)}")
    print("=" * 60)

    result = subprocess.run(cmd, check=False)
    sys.exit(result.returncode)


# -------------------------------------------------
# Local entrypoint
# -------------------------------------------------
@app.local_entrypoint()
def main(resume: bool = False):
    """
    Usage:
        python -m modal run modal_train.py            # fresh start
        python -m modal run modal_train.py --resume   # resume from checkpoint
    """
    train.remote(resume=resume)
