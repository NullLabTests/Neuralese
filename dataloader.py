from dataclasses import dataclass
from typing import Dict, Iterator, Optional
import random
import math
import torch
from torch.utils.data import IterableDataset, DataLoader
from datasets import load_dataset
from transformers import PreTrainedTokenizerBase

# Define ignore index
IGNORE_INDEX = -100

# Define the packed example class
@dataclass
class PackedExample:
    token_ids: torch.Tensor      # (S,)
    labels: torch.Tensor         # (S,), pad positions set to -100
    padding_mask: torch.Tensor   # (S,), 1 for real tokens, 0 for pad


# Define the SlimPajama packed stream class
class SlimPajamaPackedStream(IterableDataset):
    """
    Streams text from SlimPajama, tokenizes, concatenates across docs, and
    emits fixed-length packed sequences with BOS/EOS and right padding.

    Real-token budget: stops after yielding >= target_tokens real tokens
    (i.e., BOS+content+EOS, excluding pad).
    """
    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        max_length: int,
        target_tokens: int,
        split: str = "train",
        hf_repo: str = "cerebras/SlimPajama-627B",
        text_column: str = "text",
        shuffle_docs: bool = True,
        seed: int = 0,
        ds_shuffle_buffer: int = 10_000,
    ):
        super().__init__()
        assert max_length >= 4, "max_length should allow at least <bos> x <eos> <pad>"
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.target_tokens = int(target_tokens)
        self.split = split
        self.hf_repo = hf_repo
        self.text_column = text_column
        self.shuffle_docs = shuffle_docs
        self.seed = seed
        self.ds_shuffle_buffer = ds_shuffle_buffer

        # Cache special IDs
        self.pad_id = tokenizer.pad_token_id
        self.bos_id = tokenizer.bos_token_id
        self.eos_id = tokenizer.eos_token_id

    def __len__(self):
        """
        Returns the number of samples that will be produced.
        Each sample is max_length tokens, with max_content real tokens (excluding BOS/EOS).
        """
        max_content = self.max_length - 2  # room for <bos> and <eos>
        # Each sample uses at most max_content real tokens (content only)
        # Plus BOS and EOS per sample = max_length real tokens per sample
        # So: number of samples = ceil(target_tokens / max_length)
        return math.ceil(self.target_tokens / self.max_length)

    def _stream_docs(self):
        # Streaming dataset; SlimPajama commonly exposes a "train" split.
        ds = load_dataset(self.hf_repo, split=self.split, streaming=True)
        if self.shuffle_docs:
            ds = ds.shuffle(seed=self.seed, buffer_size=self.ds_shuffle_buffer)
        return iter(ds)

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        rng = random.Random(self.seed)
        doc_iter = self._stream_docs()

        token_buffer = []  # unbounded list of int token ids (no special tokens)
        produced_real = 0
        max_content = self.max_length - 2  # room for <bos> and <eos>

        while produced_real < self.target_tokens:
            # Refill buffer if needed
            while len(token_buffer) < max_content and produced_real < self.target_tokens:
                try:
                    ex = next(doc_iter)
                except StopIteration:
                    # Streaming shouldn't normally exhaust; if it does, restart iterator
                    doc_iter = self._stream_docs()
                    ex = next(doc_iter)
                text = ex.get(self.text_column, None)
                if not text:
                    continue
                # Tokenize without adding special tokens; we add BOS/EOS per sequence
                ids = self.tokenizer.encode(text, add_special_tokens=False)
                if len(ids) == 0:
                    continue
                token_buffer.extend(ids)

            # If still empty, try to fetch more docs
            if len(token_buffer) == 0:
                continue

            take = min(len(token_buffer), max_content)
            content = token_buffer[:take]
            del token_buffer[:take]

            # Build fixed-length sequence: <bos> content <eos> + pad
            seq = [self.bos_id] + content + [self.eos_id]
            real_len = len(seq)  # real tokens in this sequence
            pad_len = self.max_length - real_len
            if pad_len > 0:
                seq += [self.pad_id] * pad_len

            # padding_mask: 1 for real tokens, 0 for pad
            padding_mask = [1] * real_len + [0] * pad_len

            # labels: copy of seq with pad positions set to IGNORE_INDEX
            labels = list(seq)
            if pad_len > 0:
                for i in range(self.max_length - pad_len, self.max_length):
                    labels[i] = IGNORE_INDEX

            produced_real += real_len  # count BOS+content+EOS, exclude pad

            yield {
                "token_ids": torch.tensor(seq, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
                "padding_mask": torch.tensor(padding_mask, dtype=torch.long),
            }

# Define the simple collate function
def simple_collate(batch):
    # Items are already fixed-length tensors; just stack
    keys = batch[0].keys()
    out = {k: torch.stack([b[k] for b in batch], dim=0) for k in keys}
    return out

# Define the ensure special tokens function
def ensure_special_tokens(tok: PreTrainedTokenizerBase) -> Dict[str, int]:
    """
    Make sure <pad>, <bos>, <eos>, <query> exist and return their ids.
    """
    # 2) Add + assign distinct special tokens
    tok.add_special_tokens({
        "bos_token": "<bos>",
        "eos_token": "<eos>",
        "pad_token": "<pad>",
        "additional_special_tokens": ["<query>"],
    })
    # Be explicit in case HF kept old aliases around
    tok.bos_token = "<bos>"
    tok.eos_token = "<eos>"
    tok.pad_token = "<pad>"

    return tok


# Make the dataloaders
def make_dataloaders(train_tokens, val_tokens, max_length, tok, num_workers=0, batch_size=8, shuffle=True, 
                     *, hf_repo="cerebras/SlimPajama-627B", text_column="text", train_seed=42, val_seed=43) -> (DataLoader, DataLoader, PreTrainedTokenizerBase):
    """
    Returns train_dl, val_dl, tok

    Sizes are specified by number of real tokens (includes BOS/EOS, excludes PAD).
    Each sample is a fixed-length sequence of length `max_length`.
    """
    # Ensure special tokens exist and set padding side for consistency
    tok = ensure_special_tokens(tok)
    tok.model_max_length = max_length
    tok.padding_side = "right"

    # Streaming iterable datasets
    train_ds = SlimPajamaPackedStream(
        tokenizer=tok,
        max_length=max_length,
        target_tokens=train_tokens,
        split="train",
        hf_repo=hf_repo,
        text_column=text_column,
        shuffle_docs=shuffle,
        seed=train_seed,
        ds_shuffle_buffer=10_000,
    )

    # For validation, keep shuffle_docs=False for determinism
    val_ds = SlimPajamaPackedStream(
        tokenizer=tok,
        max_length=max_length,
        target_tokens=val_tokens,
        split="train",                # SlimPajama typically has a single split
        hf_repo=hf_repo,
        text_column=text_column,
        shuffle_docs=False,
        seed=val_seed,
        ds_shuffle_buffer=10_000,
    )

    # DataLoaders
    train_dl = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=False,               # IterableDataset cannot be shuffled by DataLoader
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=simple_collate,
        persistent_workers=(num_workers > 0),
    )

    val_dl = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=simple_collate,
        persistent_workers=(num_workers > 0),
    )

    return train_dl, val_dl, tok
