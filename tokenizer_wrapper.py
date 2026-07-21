"""
tokenizer_wrapper.py — Wrapper around the official SmolLM2 tokenizer.

Uses the HuggingFace tokenizer from SmolLM2-135M (vocab_size=49152).
"""

import torch
import warnings
from transformers import AutoTokenizer


class TokenizerWrapper:
    def __init__(self, model_id: str = "HuggingFaceTB/SmolLM2-135M", seq_len: int = 2048):
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)

        # Ensure pad token exists (needed for batching)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Override model_max_length to match our chunk size so transformers
        # does NOT emit "Token indices sequence length is longer than X" warnings.
        # We chunk tokens ourselves — this warning is irrelevant.
        self.tokenizer.model_max_length = seq_len

    @property
    def vocab_size(self) -> int:
        return len(self.tokenizer)

    @property
    def eos_token_id(self) -> int:
        return self.tokenizer.eos_token_id

    @property
    def bos_token_id(self) -> int:
        return self.tokenizer.bos_token_id or self.tokenizer.eos_token_id

    @property
    def pad_token_id(self) -> int:
        return self.tokenizer.pad_token_id

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=add_special_tokens)

    def decode(self, ids: list[int] | torch.Tensor, skip_special_tokens: bool = False) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        return self.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)
