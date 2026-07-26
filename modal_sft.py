"""
modal_sft.py - Run SmolLM2 ~50M SFT on Modal cloud GPU (B200/H100).

Setup:
    pip install modal
    python -m modal setup

Run fresh SFT:
    python -m modal run modal_sft.py

Resume SFT:
    python -m modal run modal_sft.py --resume

GPU options (change gpu= string below):
    "h100"       # H100 80GB
    "b200"       # B200 192GB
    "a100-80gb"  # A100 80GB
    "t4"         # T4 16GB (cheapest)
"""

import modal

# -------------------------------------------------
# App & Volume
# -------------------------------------------------
app = modal.App("slm-sft-smollm2")

# Reuse the same volume as pretraining (has the pretrained checkpoint)
volume = modal.Volume.from_name("slm-checkpoints", create_if_missing=True)

# Paths inside the volume
PRETRAINED_CKPT = "/checkpoints/out_smollm2_50m/ckpt_latest.pt"
SFT_OUT_DIR = "/checkpoints/out_smollm2_50m_sft"

# Files to exclude when copying source
IGNORE = [
    "__pycache__", ".git", ".gitignore",
    "out_smollm2_50m", "out_smollm2_50m_sft", "test_run", "test_sft_run",
    "modal_train.py", "modal_sft.py",
    "*.pt", "*.ckpt", "*.pth",
    "node_modules", ".agents",
    "index.html", "app.py",
    "*.md",
]

# -------------------------------------------------
# Container Image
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
        ".",
        remote_path="/app",
        ignore=IGNORE,
        copy=True,
    )
)

# -------------------------------------------------
# SFT Training Function
# -------------------------------------------------
@app.function(
    image=image,
    gpu="h100",                     # <- Change: "h100", "b200", "a100-80gb", "t4"
    timeout=60 * 60 * 12,           # 12-hour max
    volumes={"/checkpoints": volume},
    # Uncomment if datasets need auth:
    # secrets=[modal.Secret.from_name("huggingface-secret")],
)
def train(resume: bool = False):
    import subprocess
    import sys
    import os

    os.chdir("/app")

    # GPU batch size presets:
    # B200 192GB -> 8 | H100 80GB -> 4 | A100 -> 4 | T4 -> 1
    MICRO_BATCH = 4

    cmd = [
        sys.executable, "sft_train.py",
        "--device",            "cuda",
        "--micro_batch_size",  str(MICRO_BATCH),
        "--global_batch_size", "65536",
        "--dtype",             "bfloat16",
        "--pretrained_ckpt",   PRETRAINED_CKPT,
        "--out_dir",           SFT_OUT_DIR,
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
        python -m modal run modal_sft.py            # fresh SFT
        python -m modal run modal_sft.py --resume   # resume SFT
    """
    train.remote(resume=resume)
