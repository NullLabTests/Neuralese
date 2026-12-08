"""Legacy end-to-end training attempt (historical reference, not runnable).

This file is intentionally quarantined. It targets an older `IdeaCodebook`
constructor, imports a text decoder that does not exist, and calls a dataloader
factory that was removed. Running it prints this explanation instead of an
ImportError.

See `experimental/README.md` for what is missing and which pieces still work.
"""

import sys

if __name__ == "__main__":
    sys.stderr.write(
        "experimental/legacy_train.py is a historical snapshot and does not run.\n"
        "There is no supported training command yet: the text decoder is missing\n"
        "and this script predates the current config-based IdeaCodebook API.\n"
        "Use the CLI harness instead: neuralese encode / fidelity / info.\n"
    )
    raise SystemExit(2)

# --- original experimental code below (kept for context) -------------------
import torch
import torch.nn.functional as F
from dataloader import make_squad_dataloader
from model import IdeaCodebook, IdeaEncoder, IdeaDecoder
from optimizer import CosineOptimizer, codebook_loss, train
from datasets import load_dataset



# -------------------------------------------------------------
# Hyperparameters
# -------------------------------------------------------------

# Environment parameters
device = "cuda" if torch.cuda.is_available() else "cpu"
num_workers = 4
val_freq = 100
num_val_batches = 8
num_sample_batches = 2

# Training hyperparameters
train_steps = 1000
batch_size = 4
lr = 1e-4
lr_min = 1e-6
weight_decay = 0.01
loss_beta = 0.1
grad_clip = 1.0

# Encoder/Decoder hyperparameters
model_dim = 512
nhead = 8
dropout=.1
activation=F.gelu
n_layers = 6
max_length = 512
compress_ratio = 8
do_ff = True
extra_encoding = False

# Quantizer hyperparameters
codebook_size = 1024
codebook_levels = 4
decay = 0.99
eps = 1e-5

# Model hyperparameters
share_embedding = True

# Initialize the datasets and the data loaders
squad_small = load_dataset("squad_v2", split="train[:3%]", cache_dir="./hf_cache")
val_set = load_dataset("squad_v2", split="validation", cache_dir="./hf_cache")
train_dl, tok = make_squad_dataloader(squad_small, tokenize=True, max_length = max_length, batch_size=batch_size, num_workers=num_workers)
val_dl, _ = make_squad_dataloader(val_set, tokenize=True, max_length = max_length, batch_size=batch_size, num_workers=num_workers)

# Calculate conditional hyperparameters
dim_ff = 4*model_dim
warmup_steps = .03 * train_steps
vocab_size = len(tok)
validation_params = (val_freq, num_val_batches, num_sample_batches)

# Initialize the codebook model
codebook = IdeaCodebook(model_dim, compress_ratio, vocab_size, codebook_size, codebook_levels, nhead, dim_ff, dropout, n_layers, decay, eps, max_length, do_ff, share_embedding, extra_encoding)

# Initialize the optimizer and loss function
optimizer = CosineOptimizer(codebook, lr, lr_min, weight_decay, warmup_steps, train_steps)
loss_fn = codebook_loss(loss_beta)

# Train the model
results = train(codebook, train_dl, val_dl, loss_fn, optimizer, train_steps, validation_params, grad_clip = grad_clip, device = device, tokenizer = tok)



# cfg = LlamaConfig(
#     vocab_size=32000,
#     hidden_size=1024,                # set as you like
#     intermediate_size=2752,          # ~2.7x hidden for SwiGLU
#     num_hidden_layers=16,
#     num_attention_heads=16,
#     num_key_value_heads=4,           # GQA: e.g., H=16, KV=4 => 4x sharing
#     rope_theta=500000,               # long-context friendly RoPE
#     rope_scaling={"type": "linear", "factor": 2.0},  # optional
#     rms_norm_eps=1e-5,               # pre-layer RMSNorm
#     use_cache=False
# )