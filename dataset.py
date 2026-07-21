"""
dataset.py - Streaming data pipeline for FineWeb-Edu + Cosmopedia pretraining.

Loads datasets in streaming mode (no disk download required), interleaves with
configurable probabilities, tokenizes on-the-fly, and yields fixed-length chunks.
Uses a simple Python-level interleaver to avoid HuggingFace's multithreaded
interleave_datasets which causes MemoryError and socket errors on Windows laptops.
"""

import os
import random
import warnings
import torch
from datasets import load_dataset

# Suppress noisy transformers warning about sequence length > model max length.
# We chunk tokens ourselves — this warning is 100% irrelevant to us.
#
# Root cause: the warning is emitted by HF's INTERNAL logger
# (transformers.tokenization_utils_base), NOT Python's `warnings` module —
# so warnings.filterwarnings() has no effect. We silence it surgically via
# the standard logging module so other transformers messages still show.
import logging as _logging
_logging.getLogger("transformers.tokenization_utils_base").setLevel(_logging.ERROR)

# Belt-and-suspenders: also filter via Python warnings module.
warnings.filterwarnings(
    "ignore",
    message=".*longer than the specified maximum.*",
    category=UserWarning,
)

# Set a network timeout so downloads fail quickly instead of hanging silently.
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")


class StreamingDataset:
    def __init__(self, tokenizer, seq_len: int = 2048):
        self.tokenizer = tokenizer
        self.seq_len = seq_len

    def _load_fineweb(self, seed: int = 42):
        """Load FineWeb-Edu sample-10BT, train split, streaming."""
        ds = load_dataset(
            "HuggingFaceFW/fineweb-edu",
            name="sample-10BT",
            split="train",
            streaming=True,
        )
        return ds.shuffle(buffer_size=1000, seed=seed)

    def _load_cosmopedia(self, seed: int = 42):
        """Load Cosmopedia web_samples_v1, train split, streaming."""
        ds = load_dataset(
            "HuggingFaceTB/cosmopedia",
            "web_samples_v1",
            split="train",
            streaming=True,
        )
        return ds.shuffle(buffer_size=1000, seed=seed)

    def get_train_mixture(self):
        """
        Return (fineweb_ds, cosmo_ds) separately.
        Interleaving is done inside token_generator to avoid multithreading issues.
        """
        fw = self._load_fineweb(seed=42)
        cosmo = self._load_cosmopedia(seed=42)
        return fw, cosmo

    def get_val_dataset(self):
        """
        Validation stream: FineWeb-Edu with a different seed = different ordering.
        """
        return self._load_fineweb(seed=9999)

    def token_generator(self, dataset):
        """
        For validation: tokenize a single dataset stream.
        """
        return self._tokenize_stream(dataset)

    def token_generator_mixed(self, fw_dataset, cosmo_dataset, fw_prob: float = 0.70):
        """
        For training: manually interleave two dataset iterators with given probability.
        Pure Python — no threads, no buffering beyond the HF shuffle buffer.
        """
        rng = random.Random(42)
        fw_iter = iter(fw_dataset)
        cosmo_iter = iter(cosmo_dataset)

        buffer = []
        chunk_size = self.seq_len + 1

        while True:
            # Pick source according to probability
            if rng.random() < fw_prob:
                try:
                    example = next(fw_iter)
                except StopIteration:
                    fw_iter = iter(self._load_fineweb(seed=rng.randint(0, 99999)))
                    example = next(fw_iter)
            else:
                try:
                    example = next(cosmo_iter)
                except StopIteration:
                    cosmo_iter = iter(self._load_cosmopedia(seed=rng.randint(0, 99999)))
                    example = next(cosmo_iter)

            text = example.get("text", "")
            if not text or not text.strip():
                continue

            tokens = self.tokenizer.encode(text, add_special_tokens=False)
            tokens.append(self.tokenizer.eos_token_id)
            buffer.extend(tokens)

            while len(buffer) >= chunk_size:
                chunk = buffer[:chunk_size]
                buffer = buffer[chunk_size:]
                yield torch.tensor(chunk, dtype=torch.long)

    def _tokenize_stream(self, dataset):
        """Tokenize a single dataset stream into fixed-length chunks."""
        buffer = []
        chunk_size = self.seq_len + 1

        for example in dataset:
            text = example.get("text", "")
            if not text or not text.strip():
                continue

            tokens = self.tokenizer.encode(text, add_special_tokens=False)
            tokens.append(self.tokenizer.eos_token_id)
            buffer.extend(tokens)

            while len(buffer) >= chunk_size:
                chunk = buffer[:chunk_size]
                buffer = buffer[chunk_size:]
                yield torch.tensor(chunk, dtype=torch.long)
