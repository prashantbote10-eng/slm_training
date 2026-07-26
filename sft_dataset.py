"""
sft_dataset.py — SFT data pipeline for SmolLM2 ~50M fine-tuning.

Loads multiple datasets in streaming mode, applies ChatML template,
creates loss masks (train only on assistant tokens), and packs
conversations into fixed-length chunks for GPU efficiency.

Datasets:
  - SmolTalk           (general chat)
  - UltraChat 200k     (multi-turn dialogue)
  - Alpaca-GPT4        (instruction following)
  - Python code        (code generation)
  - MetaMathQA         (math/reasoning)
"""

import os
import random
import warnings
import logging as _logging
import torch
from datasets import load_dataset

# Suppress noisy HuggingFace warnings
_logging.getLogger("transformers.tokenization_utils_base").setLevel(_logging.ERROR)
warnings.filterwarnings("ignore", message=".*longer than the specified maximum.*", category=UserWarning)
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")


# Special token IDs (from SmolLM2-Instruct tokenizer)
IM_START = 1   # <|im_start|>
IM_END = 2     # <|im_end|>


class SFTDataset:
    """Handles loading, formatting, tokenizing, and packing SFT conversations."""

    def __init__(self, tokenizer, config):
        self.tokenizer = tokenizer
        self.config = config
        self.seq_len = config.max_seq_len
        self.system_prompt = config.system_prompt

    # -------------------------------------------------
    # Dataset Loading (Streaming)
    # -------------------------------------------------
    def _load_smoltalk(self, seed=42):
        """SmolTalk — general chat conversations."""
        ds = load_dataset("HuggingFaceTB/smoltalk", "all", split="train", streaming=True)
        return ds.shuffle(buffer_size=1000, seed=seed)

    def _load_ultrachat(self, split="train_sft", seed=42):
        """UltraChat 200k — multi-turn dialogue."""
        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split=split, streaming=True)
        return ds.shuffle(buffer_size=1000, seed=seed)

    def _load_alpaca(self, seed=42):
        """Alpaca-GPT4 — instruction following."""
        ds = load_dataset("vicgalle/alpaca-gpt4", split="train", streaming=True)
        return ds.shuffle(buffer_size=1000, seed=seed)

    def _load_code(self, seed=42):
        """Python code instructions — basic code generation."""
        ds = load_dataset(
            "iamtarun/python_code_instructions_18k_alpaca",
            split="train", streaming=True,
        )
        return ds.shuffle(buffer_size=1000, seed=seed)

    def _load_math(self, seed=42):
        """MetaMathQA — math reasoning."""
        ds = load_dataset("meta-math/MetaMathQA", split="train", streaming=True)
        return ds.shuffle(buffer_size=1000, seed=seed)

    # -------------------------------------------------
    # Format Normalization → Standard Messages
    # -------------------------------------------------
    def _normalize_messages(self, example, source):
        """
        Convert any dataset format to standard messages list:
        [{'role': 'user', 'content': '...'}, {'role': 'assistant', 'content': '...'}]
        """
        if source in ("smoltalk", "ultrachat"):
            # Already in messages format
            msgs = example.get("messages", [])
            if not msgs:
                return None
            # Filter to only system/user/assistant roles
            return [m for m in msgs if m.get("role") in ("system", "user", "assistant")]

        elif source in ("alpaca", "code"):
            instruction = example.get("instruction", example.get("prompt", "")).strip()
            inp = example.get("input", "").strip()
            output = example.get("output", "").strip()
            if not instruction or not output:
                return None
            user_msg = f"{instruction}\n\n{inp}" if inp else instruction
            return [
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": output},
            ]

        elif source == "math":
            query = example.get("query", "").strip()
            response = example.get("response", "").strip()
            if not query or not response:
                return None
            return [
                {"role": "user", "content": query},
                {"role": "assistant", "content": response},
            ]

        return None

    # -------------------------------------------------
    # Tokenization with Loss Masking
    # -------------------------------------------------
    def _tokenize_conversation(self, messages):
        """
        Tokenize a conversation using ChatML format and create loss mask.

        Returns:
            (input_ids, labels) — both lists of ints.
            labels[i] = input_ids[i] for assistant content + <|im_end|>,
            labels[i] = -1 for everything else (system, user, headers).
        """
        all_ids = []
        all_labels = []

        # Ensure system prompt is present
        if not messages or messages[0]["role"] != "system":
            messages = [{"role": "system", "content": self.system_prompt}] + messages

        for msg in messages:
            role = msg["role"]
            content = msg["content"]

            # Encode: <|im_start|>role\ncontent<|im_end|>\n
            header_text = f"{role}\n"
            header_ids = self.tokenizer.encode(header_text, add_special_tokens=False)
            content_ids = self.tokenizer.encode(content, add_special_tokens=False)
            newline_ids = self.tokenizer.encode("\n", add_special_tokens=False)

            # Full turn: [IM_START] + header_ids + content_ids + [IM_END] + newline_ids
            turn_ids = [IM_START] + header_ids + content_ids + [IM_END] + newline_ids

            if role == "assistant":
                # TRAIN on content + <|im_end|>, MASK header + trailing newline
                header_len = 1 + len(header_ids)  # <|im_start|> + "assistant\n"
                turn_labels = (
                    [-1] * header_len                         # mask header
                    + content_ids + [IM_END]                  # train on these
                    + [-1] * len(newline_ids)                 # mask trailing \n
                )
            else:
                # MASK everything for system/user turns
                turn_labels = [-1] * len(turn_ids)

            all_ids.extend(turn_ids)
            all_labels.extend(turn_labels)

        return all_ids, all_labels

    # -------------------------------------------------
    # Mixed Dataset Iterator
    # -------------------------------------------------
    def _iterate_mixed(self):
        """
        Interleave all datasets according to configured mix weights.
        Yields (input_ids, labels) per conversation — both as lists.
        """
        rng = random.Random(42)

        # Dataset sources with their weights
        sources = []
        weights = []

        source_loaders = {
            "smoltalk": (self._load_smoltalk, self.config.smoltalk_weight),
            "ultrachat": (lambda seed=42: self._load_ultrachat("train_sft", seed), self.config.ultrachat_weight),
            "alpaca": (self._load_alpaca, self.config.alpaca_weight),
            "code": (self._load_code, self.config.code_weight),
            "math": (self._load_math, self.config.math_weight),
        }

        # Initialize iterators (gracefully skip unavailable datasets)
        iterators = {}
        for name, (loader_fn, weight) in source_loaders.items():
            if weight <= 0:
                continue
            try:
                iterators[name] = iter(loader_fn())
                sources.append(name)
                weights.append(weight)
                print(f"  [SFT] Loaded {name} (weight={weight:.0%})")
            except Exception as e:
                print(f"  [SFT] WARNING: Could not load {name}: {e}")

        if not sources:
            raise RuntimeError("No SFT datasets could be loaded!")

        # Normalize weights
        total_w = sum(weights)
        cum_weights = []
        running = 0.0
        for w in weights:
            running += w / total_w
            cum_weights.append(running)

        while True:
            # Pick source by weighted random selection
            r = rng.random()
            source_idx = 0
            for i, cw in enumerate(cum_weights):
                if r < cw:
                    source_idx = i
                    break

            source_name = sources[source_idx]

            try:
                example = next(iterators[source_name])
            except (StopIteration, RuntimeError, OSError):
                # StopIteration = dataset exhausted
                # RuntimeError/OSError = Windows HTTP connection dropped
                # In both cases: restart the dataset with a new seed
                loader_fn = source_loaders[source_name][0]
                new_seed = rng.randint(0, 99999)
                try:
                    iterators[source_name] = iter(loader_fn(seed=new_seed))
                    example = next(iterators[source_name])
                except Exception:
                    continue

            messages = self._normalize_messages(example, source_name)
            if messages is None or len(messages) < 2:
                continue

            ids, labels = self._tokenize_conversation(messages)

            # Skip conversations that are too long (>2x seq_len) or too short
            if len(ids) < 10 or len(ids) > self.seq_len * 2:
                continue

            yield ids, labels

    def _iterate_val(self):
        """Iterate over UltraChat test_sft split for validation."""
        try:
            val_ds = self._load_ultrachat("test_sft", seed=9999)
        except Exception:
            # Fallback: use smoltalk with different seed
            val_ds = self._load_smoltalk(seed=9999)

        for example in val_ds:
            messages = self._normalize_messages(example, "ultrachat")
            if messages is None or len(messages) < 2:
                continue
            ids, labels = self._tokenize_conversation(messages)
            if len(ids) < 10 or len(ids) > self.seq_len * 2:
                continue
            yield ids, labels

    # -------------------------------------------------
    # Packed Token Generator
    # -------------------------------------------------
    def token_generator(self, split="train"):
        """
        Yield packed (input_ids, labels) tensors of shape [seq_len+1].
        Multiple conversations are packed end-to-end into fixed-length chunks.
        """
        chunk_size = self.seq_len + 1
        id_buffer = []
        label_buffer = []

        iterator = self._iterate_mixed() if split == "train" else self._iterate_val()

        for ids, labels in iterator:
            id_buffer.extend(ids)
            label_buffer.extend(labels)

            while len(id_buffer) >= chunk_size:
                id_chunk = id_buffer[:chunk_size]
                label_chunk = label_buffer[:chunk_size]
                id_buffer = id_buffer[chunk_size:]
                label_buffer = label_buffer[chunk_size:]
                yield (
                    torch.tensor(id_chunk, dtype=torch.long),
                    torch.tensor(label_chunk, dtype=torch.long),
                )


# -------------------------------------------------
# PyTorch IterableDataset Wrapper
# -------------------------------------------------
class SFTIterableDataset(torch.utils.data.IterableDataset):
    """Wraps SFTDataset as a PyTorch IterableDataset for DataLoader."""

    def __init__(self, sft_dataset, split="train"):
        super().__init__()
        self.sft_dataset = sft_dataset
        self.split = split

    def __iter__(self):
        for input_ids, labels in self.sft_dataset.token_generator(self.split):
            # Stack into [2, seq_len+1] — row 0 = input_ids, row 1 = labels
            yield torch.stack([input_ids, labels], dim=0)


def create_sft_dataloader(sft_dataset, batch_size, split="train", num_workers=0, pin_memory=False):
    """Create a DataLoader for SFT training/validation."""
    ds = SFTIterableDataset(sft_dataset, split=split)
    return torch.utils.data.DataLoader(
        ds,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
