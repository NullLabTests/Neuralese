import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaModel

# NOTE: The encoder currently runs the backbone bidirectionally (see IdeaEncoder).
# NOTE: Kernels are not optimized at all
# NOTE: Variable query injection is set up in a broken way
# NOTE: A full attention mask is being materialized
#
# FIXED (2026-12): Quantization initialization. Codebooks are now initialized at the
#   scale of the encoder's RMS-normalized residual stream (unit variance per coordinate)
#   instead of randn/sqrt(dim), which made every code vector far too small. EMA updates
#   guard empty batches, and the unused-code reset now actually assigns new vectors.
#   See IdeaRVQ.reset_parameters() and IdeaRVQ._reset_unused_embeddings().
# FIXED (2026-12): Transformers 5.x config compatibility (rope_theta / attention_dropout).
# REMAINING: query-injection ergonomics and full attention-mask materialization.



######################################################################
######################## Helper Functions ############################
######################################################################


def _get_rope_theta(cfg, default: float = 1_000_000.0) -> float:
    """
    Read the RoPE theta from a LlamaConfig across Transformers versions.

    Transformers < 5 exposed ``cfg.rope_theta``. Transformers >= 5 stores the
    value under ``cfg.rope_parameters`` (a dict). Supporting both keeps this
    research code usable without pinning an old release.
    """
    rope_params = getattr(cfg, "rope_parameters", None)
    if isinstance(rope_params, dict) and rope_params.get("rope_theta") is not None:
        return float(rope_params["rope_theta"])
    return float(getattr(cfg, "rope_theta", default))


def _get_attention_dropout(cfg) -> float:
    """Read attention dropout across Transformers config versions."""
    return float(getattr(cfg, "attn_dropout", getattr(cfg, "attention_dropout", 0.0)))


@torch.no_grad()
def make_llama_override_mask(padding_mask: torch.Tensor, attn2d: torch.Tensor | None = None) -> torch.Tensor:
    """
    Inputs:
      padding_mask: (B, S) with 1 for real tokens, 0 for pads (right-padded)
      attn2d: (S, S) additive attention bias to use as-is. If None, use bidirectional (zeros).

    Output:
      (B, 1, S, S) additive mask suitable for overriding LLaMA’s causal mask.
      0 = allowed, -inf = blocked. Pads are masked for both queries and keys.
    """
    B, S = padding_mask.shape
    device = padding_mask.device
    neg_inf = torch.finfo(torch.float32).min

    if attn2d is None:
        bias = torch.zeros((B, 1, S, S), dtype=torch.float32, device=device)
    else:
        bias = attn2d.to(torch.float32, copy=False).view(1, 1, S, S).expand(B, 1, S, S).clone()

    pad = (padding_mask == 0)  # (B, S) True where padded
    # Mask KEYS (columns)
    bias.masked_fill_(pad.view(B, 1, 1, S), neg_inf)
    # Mask QUERIES (rows)
    bias.masked_fill_(pad.view(B, 1, S, 1), neg_inf)

    return bias


@torch.no_grad()
def make_query_key_padding_mask(query_mask, key_mask, dtype = torch.float32) -> torch.Tensor:
    """
    Make an additive attention mask for bidirectional attention.

    Inputs:
      query_mask: (B, Q) with 1=real, 0=pad
      key_mask:   (B, S) with 1=real, 0=pad

    Output:
      (B, 1, Q, S) with 0 for allowed positions and -inf where either side is pad.
    """
    pad = (query_mask == 0).unsqueeze(2) | (key_mask == 0).unsqueeze(1)  # (B, Q, S)
    pad = pad.unsqueeze(1)                                                # (B, 1, Q, S)

    mask = torch.zeros(pad.shape, dtype=dtype, device=query_mask.device)
    return mask.masked_fill(pad, -torch.inf)



@torch.no_grad()
def insert_queries_frequency(tokens: torch.Tensor,
                             padding_mask: torch.Tensor,
                             frequency: int,
                             query_id: int,
                             pad_id: int):
    """
    tokens:        (B, S) int64
    padding_mask:  (B, S) 1 for real tokens, 0 for pad tokens (right-padded)
    frequency:     insert a query token after every k real tokens
    query_id:      token id to insert
    pad_id:        pad token id

    Returns:
      out_tokens:  (B, S_out)
      q_indices:   (B, S_out) 1 at positions where a query was inserted, else 0
      new_mask:    (B, S_out) 1 for real tokens (original + queries), 0 for pads
    """
    B, S = tokens.shape
    device = tokens.device
    k = int(frequency)

    # --- lengths & counts ---
    # Ensure lengths are torch.long for repeat_interleave offsets
    lengths = padding_mask.sum(dim=1).to(torch.long)              # (B,)
    m = (lengths // k)                                            # full k-blocks
    r = (lengths % k)                                             # remainder
    q_count = m + (r > 0).to(torch.long)                          # ceil(lengths/k), 0 if lengths==0

    # Output size per row and batch max (never shrink below S to keep shape stable)
    L_out = lengths + q_count                                     # (B,)
    S_out = int(torch.maximum(L_out.max(), torch.tensor(S, device=device)).item())

    # --- init outputs ---
    out_tokens = torch.full((B, S_out), pad_id, dtype=tokens.dtype, device=device)
    q_indices  = torch.zeros((B, S_out), dtype=tokens.dtype, device=device)      # 1 at query slots
    new_mask   = torch.zeros((B, S_out), dtype=padding_mask.dtype, device=device) # 1 real, 0 pad

    # --- place real tokens ---
    # Absolute positions 0..S-1 (padded on the right). Only keep non-pad via mask.
    pos = torch.arange(S, device=device).unsqueeze(0).expand(B, S)               # (B,S)
    out_pos_real = pos + (pos // k)                                              # (B,S)

    nonpad = (padding_mask > 0)                                                  # (B,S) bool from 1/0 input

    # Flattened indexing with per-batch offsets
    flat_tokens  = tokens[nonpad]                                                # (sum lengths,)
    flat_out_pos = out_pos_real[nonpad]                                          # (sum lengths,)
    offsets = (torch.arange(B, device=device) * S_out)                           # (B,)
    flat_offsets = offsets.repeat_interleave(lengths)                            # (sum lengths,)
    lin_idx_real = flat_out_pos + flat_offsets

    out_tokens.view(-1)[lin_idx_real] = flat_tokens
    new_mask.view(-1)[lin_idx_real]   = 1                                        # mark as real

    # --- place queries after each full k-block: positions j*k + (j-1), for j=1..m_b ---
    mmax = int(m.max().item()) if B > 0 else 0
    if mmax > 0:
        j = torch.arange(1, mmax + 1, device=device).unsqueeze(0).expand(B, mmax)   # (B,mmax)
        mask_full = j <= m.unsqueeze(1)                                             # (B,mmax) bool
        q_pos_full = j * k + (j - 1)                                                # (B,mmax)

        flat_qpos_full = q_pos_full[mask_full]                                      # (sum m,)
        flat_off_full  = offsets.repeat_interleave(m)                                # (sum m,)
        lin_idx_q_full = flat_qpos_full + flat_off_full

        out_tokens.view(-1)[lin_idx_q_full] = query_id
        q_indices.view(-1)[lin_idx_q_full]  = 1
        new_mask.view(-1)[lin_idx_q_full]   = 1                                     # mark as real

    # --- place the trailing query after tail (if any): at position lengths + m ---
    mask_rem = (r > 0) & (lengths > 0)
    if mask_rem.any():
        lin_idx_q_rem = (lengths + m)[mask_rem] + offsets[mask_rem]
        out_tokens.view(-1)[lin_idx_q_rem] = query_id
        q_indices.view(-1)[lin_idx_q_rem]  = 1
        new_mask.view(-1)[lin_idx_q_rem]   = 1

    return out_tokens, q_indices, new_mask





######################################################################
######################### Helper Classes #############################
######################################################################
class QuantizerConfig:
    """
    Configuration for the IdeaRVQ quantizer.

    ``init_scale`` is the per-coordinate standard deviation used to initialize
    codebook vectors. The default of 1.0 matches the scale of an RMS-normalized
    residual stream whose norm weight is initialized to one. The old default
    (randn / sqrt(dim)) produced code vectors with an L2 norm of ~1, orders of
    magnitude below the encoder activations, so nearest-neighbour search was
    effectively arbitrary at initialization.
    """
    def __init__(self, codebook_size, num_quantizers, decay, eps,
                 init_scale: float = 1.0,
                 dead_code_threshold: float = 0.01,
                 reset_every: int = 100):
        self.codebook_size = codebook_size
        self.num_quantizers = num_quantizers
        self.decay = decay
        self.eps = eps
        self.init_scale = init_scale
        self.dead_code_threshold = dead_code_threshold
        self.reset_every = reset_every


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps
    def forward(self, x):
        n2 = x.float().pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(n2 + self.eps)
        return x.to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden_mult=2.0, bias=False):
        super().__init__()
        inner = int(hidden_mult * dim)
        self.up = nn.Linear(dim, 2 * inner, bias=bias)
        self.down = nn.Linear(inner, dim, bias=bias)
    def forward(self, x):
        u, v = self.up(x).chunk(2, dim=-1)
        return self.down(torch.nn.functional.silu(u) * v)


class RotaryEmbedding(nn.Module):
    """ Batched RoPE apply for (B,H,L,Dh). """
    def __init__(self, head_dim, max_pos, theta=1_000_000.0, dtype=torch.float32, device=None):
        super().__init__()
        assert head_dim % 2 == 0
        half = head_dim // 2
        device = device or torch.device("cpu")
        inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=device, dtype=dtype) / half))
        t = torch.arange(max_pos, device=device, dtype=dtype)
        freqs = torch.outer(t, inv_freq)                    # [max_pos, half]
        cos = torch.cos(freqs); sin = torch.sin(freqs)      # [max_pos, half]
        # interleave to [max_pos, Dh]
        cos_full = torch.stack([cos, cos], dim=-1).reshape(max_pos, head_dim)
        sin_full = torch.stack([sin, sin], dim=-1).reshape(max_pos, head_dim)
        self.register_buffer("cos", cos_full, persistent=False)
        self.register_buffer("sin", sin_full, persistent=False)

    def forward(self, x, pos):  # x: (B,H,L,Dh), pos: (B,L) long
        B, H, L, Dh = x.shape
        cos = self.cos[pos]            # (B,L,Dh)
        sin = self.sin[pos]            # (B,L,Dh)
        # broadcast cos/sin over heads
        cos = cos.unsqueeze(1)         # (B,1,L,Dh)
        sin = sin.unsqueeze(1)         # (B,1,L,Dh)
        x_even = x[..., ::2]; x_odd = x[..., 1::2]
        cos_e = cos[..., ::2]; sin_e = sin[..., ::2]
        xe = x_even * cos_e - x_odd * sin_e
        xo = x_odd  * cos_e + x_even * sin_e
        out = torch.empty_like(x)
        out[..., ::2] = xe
        out[..., 1::2] = xo
        return out


class GroupedQAttentionBlock(nn.Module):
    """
    A grouped Q-attention block that takes in a tensor of shape (B,S,D) and returns a tensor of shape (B,Q_max,D)
    --Args--
        d_model: int
        n_heads: int
        n_kv_heads: int
        head_dim: int
        max_seq_len: int
        rope_theta: float
        attn_dropout: float
        linear_bias: bool
        ffn_mult: float
    --Returns--
        out: (B,Q_max,D)
        q_valid_mask: (B,Q_max)  True where a query slot is real
        q_lengths: (B,)
    """
    def __init__(self, d_model, n_heads, n_kv_heads, head_dim, max_seq_len,
                 rope_theta=1_000_000.0, attn_dropout=0.0, linear_bias=False, ffn_mult=2.0):
        super().__init__()
        assert n_heads % n_kv_heads == 0
        assert d_model == n_heads * head_dim
        
        # Initialize the attributes
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.group = n_heads // n_kv_heads
        self.attn_dropout = attn_dropout

        # Initialize the normalization layers and rope
        self.norm_attn = RMSNorm(d_model)
        self.norm_ffn  = RMSNorm(d_model)
        self.rope = RotaryEmbedding(head_dim, max_pos=max_seq_len, theta=rope_theta)

        # Initialize the projection layers
        self.q_proj = nn.Linear(d_model, n_heads   * head_dim, bias=linear_bias)
        self.k_proj = nn.Linear(d_model, n_kv_heads* head_dim, bias=linear_bias)
        self.v_proj = nn.Linear(d_model, n_kv_heads* head_dim, bias=linear_bias)
        self.o_proj = nn.Linear(n_heads * head_dim, d_model, bias=linear_bias)

        # Initialize the FFN layers
        self.ffn  = SwiGLU(d_model, hidden_mult=ffn_mult, bias=linear_bias)


    @torch.no_grad()
    def _pack_indices(self, mask: torch.Tensor):
        """
        Given mask (B,S) True=keep, produce:
          idx_map: (B, L_max) positions (padded with 0),
          pad_mask: (B, L_max) True where real,
          lengths: (B,)
        NO PYTHON LOOPS: uses scatter_reduce('amax').
        """
        # Get the shape of the mask and the device, and the maximum length of the mask
        B, S = mask.shape
        device = mask.device
        lengths = mask.sum(dim=1)                              # (B,)
        L_max = int(lengths.max().item()) if B > 0 else 0

        # If there are no valid tokens, return an empty index map, pad mask, and lengths
        if L_max == 0:
            idx_map = torch.zeros((B, 1), dtype=torch.long, device=device)
            pad_mask = torch.zeros((B, 1), dtype=torch.bool, device=device)
            return idx_map, pad_mask, lengths, 1

        # ranks 0..(len-1) at True positions, arbitrary at False
        ranks = (mask.int().cumsum(dim=1) - 1).clamp_min(0)    # (B,S)
        pos = torch.arange(S, device=device).expand(B, S)      # (B,S)
        src = (pos + 1) * mask.int()                           # 0 for False, pos+1 for True
        idx_map = torch.zeros((B, L_max), dtype=torch.long, device=device)
        
        # Max keeps the last valid write among collisions, zeros don't override positives
        idx_map.scatter_reduce_(1, ranks.clamp_max(L_max-1), src, reduce='amax')
        idx_map = idx_map - 1                                  # -1 where no write
        pad_mask = idx_map.ge(0)
        idx_map = idx_map.clamp_min(0)
        return idx_map, pad_mask, lengths, L_max


    def forward(self, x, q_mask, attn_mask, key_padding_mask):
        """
        x: (B,S,D)
        q_mask: (B,S) 1 where token is a query, 0 where not
        key_padding_mask: (B,S) 1 where valid, 0 where padded
        attn_bias: optional additive mask broadcastable to (B,H,Q,S) (e.g., structure masks)
        """
        # Get the shape of the input and make valid q, k, and v masks
        B, S, D = x.shape
        device = x.device
        q_valid = q_mask * key_padding_mask

        # Pre-norm
        x_norm = self.norm_attn(x)   # (B,S,D)

        # ---- pack Q (only q tokens) ----
        q_idx_map, q_pad_mask, q_lengths, Q_max = self._pack_indices(q_valid)     # (B,Q_max)
        gather_q = q_idx_map.unsqueeze(-1).expand(B, Q_max, D)                     # (B,Q_max,D)
        x_q = x_norm.gather(1, gather_q)                                           # (B,Q_max,D)
        # x_q_res = x.gather(1, gather_q)                                            # (B,Q_max,D) residual slice

        # ---- projections ----
        q = self.q_proj(x_q).view(B, Q_max, self.n_heads, self.head_dim).permute(0, 2, 1, 3)      # (B,H,Q_max,Dh)
        k = self.k_proj(x_norm).view(B, S, self.n_kv_heads, self.head_dim).permute(0, 2, 1, 3)  # (B,Hkv,S,Dh)
        v = self.v_proj(x_norm).view(B, S, self.n_kv_heads, self.head_dim).permute(0, 2, 1, 3)  # (B,Hkv,S,Dh)

        # ---- RoPE positions ----
        # get the positions of the valid tokens for q
        trimmed_pos = (key_padding_mask.cumsum(dim=1) - 1).clamp_min(0)                                  # (B,S)
        q_pos = trimmed_pos.gather(1, q_idx_map)                                                    # (B,Q_max)
        
        # get the positions of the valid tokens for k and v and apply RoPE
        k_pos = torch.arange(S, device=device).unsqueeze(0).expand(B, S)                    # (B,S)
        q = self.rope(q, q_pos)                              # (B,H,Q_max,Dh)
        k = self.rope(k, k_pos)                              # (B,Hkv,S,Dh)

        # ---- GQA broadcast (expand KV heads) ----
        if self.group > 1:
            k = k.repeat_interleave(self.group, dim=1)       # (B,H,S,Dh)
            v = v.repeat_interleave(self.group, dim=1)       # (B,H,S,Dh)
        
        # ---- make the query key padding mask ----
        qk_pad_mask = make_query_key_padding_mask(q_pad_mask, key_padding_mask)

        # ---- SDPA (single fused call, no loops) ----
        attn_out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_dropout if self.training else 0.0, is_causal=False)  # (B,H,Q,Dh)

        # zero out padded Q rows
        attn_out = attn_out.masked_fill(~q_pad_mask[:, None, :, None], 0)

        # ---- merge heads + o_proj ----
        attn_out = attn_out.permute(0, 2, 1, 3).reshape(B, Q_max, self.n_heads * self.head_dim)   # (B,Q,D)
        y_q = self.o_proj(attn_out)  
        # y_q = x_q_res + self.o_proj(attn_out) # resid only at q

        # ---- FFN on q outputs (pre-norm) ----
        y_q = y_q + self.ffn(self.norm_ffn(y_q))
        y_q = y_q.masked_fill(~q_pad_mask[:, :, None], 0)

        # return the output, the padded mask, and the lengths
        return y_q, q_pad_mask, q_lengths




######################################################################
############################ Models ##################################
######################################################################

class IdeaEncoder(nn.Module):
    def __init__(self, cfg, custom_mask=None, linear_bias=False, shared_embedding=True):
        super().__init__()
        # Initialize the custom mask
        self.custom_mask = custom_mask
        self.linear_bias = linear_bias
        self.shared_embedding = shared_embedding
        
        # subtract one layer from the backbone. If shared embedding, remove the embedding table to save memory
        cfg.num_hidden_layers = cfg.num_hidden_layers - 1
        if self.shared_embedding:
            cfg.vocab_size = 1
            
        # Set the attention implementation to SDPA
        cfg.attn_implementation = "sdpa"
        
        # Initialize the backbone model and the final layer
        self.backbone = LlamaModel(cfg)
        self.final_layer = GroupedQAttentionBlock(cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.hidden_size // cfg.num_attention_heads, 
                                                  cfg.max_position_embeddings, rope_theta=_get_rope_theta(cfg), attn_dropout=_get_attention_dropout(cfg), linear_bias=self.linear_bias, ffn_mult=cfg.intermediate_size / cfg.hidden_size)

        # If we don't have a custom mask, set the is_causal attribute to False
        if self.custom_mask is None:
            for m in self.backbone.modules():
                if hasattr(m, "is_causal"):
                    m.is_causal = False

    def forward(self, tokens, query_indices, key_padding_mask, attn_bias=None):
        """
        tokens: (B,S) LongTensor of tokens
        query_indices: (B,Q_max) LongTensor of query indices
        key_padding_mask: (B,S) BoolTensor of key padding mask
        --Returns--
            x: (B,Q_max,D) FloatTensor of embeddings
            pad_mask: (B,Q_max) BoolTensor of padded mask
            lengths: (B,) LongTensor of lengths
        """
        # Get the attention mask for the padded keys
        attn_mask = make_llama_override_mask(key_padding_mask, attn_bias)
        
        # If the embedding is shared, pass the embeddings through the backbone
        if self.shared_embedding:
            x = self.backbone(inputs_embeds = tokens, attention_mask = attn_mask).last_hidden_state
        
        # Otherwise, pass the tokens through the backbone
        else:
            x = self.backbone(input_ids = tokens, attention_mask = attn_mask).last_hidden_state
        
        # Pass the output through the final layer
        x, pad_mask, lengths = self.final_layer(x, query_indices, attn_mask, key_padding_mask)
        return x, pad_mask, lengths
    

class IdeaRVQ(nn.Module):
    def __init__(self, dim, cfg):
        super().__init__()
        self.dim = dim
        self.codebook_size = cfg.codebook_size
        self.num_quantizers = cfg.num_quantizers
        self.decay = cfg.decay
        self.eps = cfg.eps
        self.init_scale = float(getattr(cfg, "init_scale", 1.0))
        self.dead_code_threshold = float(getattr(cfg, "dead_code_threshold", 0.01))
        self.reset_every = int(getattr(cfg, "reset_every", 100))
        self._steps = 0

        # Stack M independent codebooks: (M, K, D). Code vectors are EMA-updated,
        # so they are parameters for state_dict/buffer semantics but receive no gradient.
        self.embeddings = nn.Parameter(
            torch.empty(self.num_quantizers, self.codebook_size, self.dim),
            requires_grad=False,
        )
        self.register_buffer("ema_cluster_size", torch.zeros(self.num_quantizers, self.codebook_size))
        self.register_buffer("ema_codebook", torch.empty_like(self.embeddings.data))
        self.reset_parameters()


    @torch.no_grad()
    def reset_parameters(self, generator: torch.Generator | None = None):
        """
        Re-initialize all codebooks and their EMA buffers consistently.

        The important detail is the scale: the encoder ends in an RMS-normalized
        residual stream, so each coordinate is O(1). Initializing with
        randn / sqrt(dim) gives code vectors with L2 norm ~1, while activations
        have L2 norm ~sqrt(dim); the nearest-code assignment is then dominated
        by the activation norm and carries almost no information.
        """
        dev = self.embeddings.device
        dtype = self.embeddings.dtype
        noise = torch.randn(
            self.num_quantizers, self.codebook_size, self.dim,
            generator=generator, device=dev, dtype=torch.float32,
        ).to(device=dev, dtype=dtype)
        self.embeddings.data.copy_(noise * self.init_scale)
        self.ema_codebook.copy_(self.embeddings.data)
        self.ema_cluster_size.zero_()
        self._steps = 0


    @torch.no_grad()
    def initialize_from_data(self, z_e: torch.Tensor, qvalid_mask: torch.Tensor | None = None):
        """
        Data-aware initialization: seed each RVQ level from real encoder residuals.

        This is the initialization used by ``neuralese.runtime.build_demo_model``
        so the dummy model produces codes at the correct scale. It is also safe to
        call on the first training batch. Call it only before training; it replaces
        the learned codebooks.
        """
        if qvalid_mask is None:
            data = z_e.reshape(-1, self.dim)
        else:
            data = z_e.reshape(-1, self.dim)[qvalid_mask.reshape(-1).bool()]
        if data.numel() == 0:
            return

        residual = data.clone()
        for level in range(self.num_quantizers):
            n = residual.shape[0]
            if n >= self.codebook_size:
                pick = torch.randperm(n, device=residual.device)[: self.codebook_size]
            else:
                pick = torch.randint(0, n, (self.codebook_size,), device=residual.device)
            vectors = residual[pick].to(self.embeddings.dtype)
            self.embeddings.data[level].copy_(vectors)

            # Assign current data to the seeded codes and compute the next residual.
            dists = self._compute_distances(residual, vectors)
            idx = torch.argmin(dists, dim=-1)
            residual = residual - vectors[idx]

            # Treat each seeded code as having one observation so the first EMA
            # update is stable and does not immediately shrink unused codes to zero.
            self.ema_cluster_size[level].fill_(1.0)
            self.ema_codebook[level].copy_(vectors)

        self._steps = 0


    @staticmethod
    def _compute_distances(x: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
        # Get the norms of x and e
        x_norm = x.pow(2).sum(-1, keepdim=True)
        e_norm = codebook.pow(2).sum(-1, keepdim=True).T

        # return the calculated distances
        return x_norm + e_norm - 2 * x @ codebook.T


    def _update_ema_codebook(self, indices, pad_mask, residual, level):
        # If training, do the following update with no grad
        if self.training:
            with torch.no_grad():
                one_hot = F.one_hot(indices.clamp(min=0), self.codebook_size).type_as(residual)
                one_hot[pad_mask] = 0                  # ignore padding

                # batch stats
                batch_count = one_hot.sum(0)           # (K,)
                batch_sum   = one_hot.T @ residual      # (K, D)

                # update buffers
                self.ema_cluster_size[level] = self.decay * self.ema_cluster_size[level] + (1 - self.decay) * batch_count
                self.ema_codebook[level] = self.decay * self.ema_codebook[level] + (1 - self.decay) * batch_sum

                # normalise to get new codebook. Guard the all-padding / first-batch
                # case where the EMA mass can be exactly zero.
                n = self.ema_cluster_size[level].sum()
                if n <= 0:
                    return

                # Laplace smoothing to keep rarely-used codes from blowing up
                cluster_size = (self.ema_cluster_size[level] + self.eps) / (n + self.codebook_size * self.eps) * n
                self.embeddings.data[level] = self.ema_codebook[level] / cluster_size.clamp_min(self.eps).unsqueeze(1)


    @torch.no_grad()
    def _reset_unused_embeddings(self, threshold: float, sample: torch.Tensor | None = None) -> int:
        """
        Re-seed codes whose EMA mass is below ``threshold`` times the mean mass.

        ``sample`` (valid encoder activations, shape (N, D)) is used as the source
        when available; this is the standard VQ dead-code restart and is much more
        useful than re-drawing noise. Returns the number of codes reset.
        """
        reset_count = 0
        for level in range(self.num_quantizers):
            cluster_size = self.ema_cluster_size[level]
            mean_size = cluster_size.mean()
            if mean_size <= 0:
                dead = torch.ones_like(cluster_size, dtype=torch.bool)
            else:
                dead = cluster_size < (threshold * mean_size)

            n_dead = int(dead.sum().item())
            if n_dead == 0:
                continue

            if sample is not None and sample.numel() > 0:
                # Sample with replacement; rows are valid encoder outputs at this level.
                pick = torch.randint(0, sample.shape[0], (n_dead,), device=sample.device)
                new_vectors = sample[pick].to(self.embeddings.dtype)
            else:
                new_vectors = torch.randn(
                    n_dead, self.dim, device=self.embeddings.device,
                    dtype=self.embeddings.dtype,
                ) * self.init_scale

            self.embeddings.data[level, dead] = new_vectors
            # Keep the EMA state consistent with the new vectors so the next
            # update does not immediately divide them back down to zero.
            fill = mean_size.clamp_min(1.0)
            self.ema_cluster_size[level, dead] = fill
            self.ema_codebook[level, dead] = new_vectors * fill
            reset_count += n_dead

        return reset_count


    def decode(self, indices: torch.Tensor) -> torch.Tensor:
        """
        Reconstruct continuous latents from RVQ indices.

        ``indices`` has shape (..., num_quantizers), with -1 for padded steps.
        The reconstruction is the sum of the selected code vectors at each level,
        matching the residual quantizer's forward pass. This is a *latent*
        reconstruction; this repository does not include a text decoder.
        """
        if indices.shape[-1] != self.num_quantizers:
            raise ValueError(
                f"Expected last dimension {self.num_quantizers}, got {indices.shape[-1]}"
            )
        out = torch.zeros(
            *indices.shape[:-1], self.dim,
            device=self.embeddings.device, dtype=self.embeddings.dtype,
        )
        for level in range(self.num_quantizers):
            idx = indices[..., level]
            valid = idx >= 0
            vectors = self.embeddings[level][idx.clamp_min(0)]
            out = out + vectors * valid.unsqueeze(-1).to(vectors.dtype)
        return out


    def forward(self, z_e: torch.Tensor, qvalid_mask: torch.Tensor):
        # ``qvalid_mask`` follows the encoder convention: True = real query step.
        # The previous implementation treated it as a padding mask and therefore
        # marked every real query as -1 on the first forward pass.
        B, T, D = z_e.shape
        z_e_flat = z_e.reshape(-1, self.dim)               # (N, D)
        residual = z_e_flat                                # running residual
        valid_mask = qvalid_mask.view(-1).bool()           # (N,) non-padding vectors
        pad_mask = ~valid_mask                             # (N,) padding vectors

        # initialize the quantized total, the commmitment loss total, and all indicies
        q_total = torch.zeros_like(z_e_flat)
        commitment_loss_total = torch.tensor(0.0, device=z_e.device)
        all_indices = []

        # Loop through the quantizer levels and get the codebook
        for m in range(self.num_quantizers):
            codebook = self.embeddings[m]                  # (K, D)

            # nearest neighbor search, get index of closest codebook, and reocrd indices
            dists = self._compute_distances(residual, codebook)
            indices = torch.argmin(dists, dim=-1)          # (N,)
            q_m = codebook[indices]                        # (N, D)
            q_m[pad_mask] = 0
            indices[pad_mask] = -1
            all_indices.append(indices)

            # get the commitment loss
            if valid_mask.any():
                commitment_loss_total += F.mse_loss(residual[valid_mask], q_m.detach()[valid_mask])

            # Update the current vector quantization, calculate the residual, and update the codebook
            self._update_ema_codebook(indices, pad_mask, residual, m)
            q_total = q_total + q_m
            residual = residual - q_m

        # Periodically restart dead codes from real encoder activations. This is
        # a no-op in eval mode and is intentionally infrequent.
        if self.training and self.reset_every > 0:
            self._steps += 1
            if self._steps % self.reset_every == 0:
                self._reset_unused_embeddings(
                    self.dead_code_threshold,
                    z_e_flat[valid_mask] if valid_mask.any() else None,
                )

        # straight-through estimator
        q_total[pad_mask] = z_e_flat[pad_mask].to(q_total.dtype) # Ignore quantization of padding vectors
        quantized_st = z_e_flat + (q_total - z_e_flat).detach()
        quantized_st = quantized_st.view((B,T,D))

        # Get the indices in the right format and return everything
        all_indices = torch.stack(all_indices, dim=0).transpose(0, 1).view(B, T, self.num_quantizers)
        return quantized_st, all_indices, commitment_loss_total / self.num_quantizers




######################################################################
############################ Codebook ################################
######################################################################

class IdeaCodebook(nn.Module):
    def __init__(self, encoder_cfg, quantizer_cfg, decoder_cfg, compress_ratio, query_token_id, pad_token_id, 
                 encoder_mask = None, decoder_mask = None, max_length = 512, share_embedding = True, linear_bias = False):
        super().__init__()

        # Initialize the hyperparaeters
        self.encoder_cfg = encoder_cfg
        self.quantizer_cfg = quantizer_cfg
        self.decoder_cfg = decoder_cfg
        self.compress_ratio = compress_ratio
        self.encoder_mask = encoder_mask
        self.decoder_mask = decoder_mask
        self.query_token_id = query_token_id
        self.pad_token_id = pad_token_id
        self.max_length = max_length
        self.share_embedding = share_embedding
        self.linear_bias = linear_bias
        
        # Get the hidden size and assert they are all the same
        self.hidden_size = self.encoder_cfg.hidden_size
        # assert self.hidden_size == self.quantizer_cfg.dim
        # assert self.hidden_size == self.decoder_cfg.hidden_size
        
        # If the embedding is shared, initialize it, otherwise, make it none
        if self.share_embedding:
            self.embedding = nn.Embedding(self.encoder_cfg.vocab_size, self.hidden_size)
        else:
            self.embedding = None

        # Initialize the encoder, quantizer, and decoder
        self.encoder = IdeaEncoder(self.encoder_cfg, self.encoder_mask, self.linear_bias, self.share_embedding)
        self.quantizer = IdeaRVQ(self.hidden_size, self.quantizer_cfg)
        # self.decoder = IdeaDecoder(self.decoder_cfg, self.decoder_mask, self.linear_bias) # need to pass in embedding if shared
        
        # # Initialize the final projection and logit scale
        # self.linear_proj = nn.Linear(self.hidden_size, self.encoder_cfg.vocab_size, bias=self.linear_bias)
        # self.register_buffer("logit_scale", torch.tensor(self.hidden_size ** -0.5))
        

    def encode(self, tokens, tokens_key_padding_mask):
        """
        Run the real IdeaEncoder -> IdeaRVQ path and return the quantized latents.

        Returns
        -------
        quantized : (B, Q, D) float tensor
            Straight-through quantized encoder outputs (sum of RVQ levels).
        indices : (B, Q, M) long tensor
            One codebook index per query step and RVQ level. Padded query
            positions are -1.
        commitment_loss : scalar tensor
            Mean commitment loss across RVQ levels.
        compressed : (B, Q, D) float tensor
            Pre-quantization encoder outputs (used for fidelity metrics).
        qvalid_mask : (B, Q) bool tensor
            True where a query step is real (the encoder's convention).
        """
        # Get the encoding tokens, query indices, and padding mask
        encoding_tokens, q_indices, padding_mask = insert_queries_frequency(
            tokens, tokens_key_padding_mask, self.compress_ratio,
            self.query_token_id, self.pad_token_id,
        )

        # If the embedding is shared, embed the tokens and encoding tokens
        if self.share_embedding:
            encoding_tokens = self.embedding(encoding_tokens)
        else:
            # The non-shared path expects already-embedded inputs.
            pass

        # Pass the encoding tokens, query indices, and padding mask through the encoder
        compressed, qvalid_mask, lengths = self.encoder(encoding_tokens, q_indices, padding_mask)

        # Quantize the compressed embeddings with the RVQ
        quantized, indices, commitment_loss = self.quantizer(compressed, qvalid_mask)

        # ``lengths`` is kept in the return of IdeaEncoder for future decoder work.
        return quantized, indices, commitment_loss, compressed, qvalid_mask

    def decode(self, indices):
        """
        Reconstruct continuous latents from (B, Q, M) RVQ indices.

        Note: this is a latent-space reconstruction. The text decoder is not
        implemented in this repository (see the TODO at the top of model.py).
        """
        if not torch.is_tensor(indices):
            indices = torch.as_tensor(indices, device=self.quantizer.embeddings.device)
        if indices.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
            indices = indices.long()
        return self.quantizer.decode(indices)

    def forward(self, tokens, tokens_key_padding_mask):
        # The encoder + quantizer are real; the text decoder is intentionally
        # left unimplemented so downstream users do not mistake this research
        # harness for a complete sequence-to-sequence model.
        _, indices, commitment_loss, _, _ = self.encode(tokens, tokens_key_padding_mask)
        raise NotImplementedError(
            "Decoder not implemented: IdeaCodebook exposes encode()/decode() for "
            "latent-space experiments, but no text decoder is shipped."
        )











































# ######################################################################
# ############################# Layers #################################
# ######################################################################

# # -------------------------------------------------------------
# # RMSNorm (Root‑Mean‑Square LayerNorm) implementation
# # -------------------------------------------------------------
# class RMSNorm(nn.Module):
#     def __init__(self, d_model, eps=1e-8):
#         super().__init__()
#         self.eps = eps
#         self.scale = nn.Parameter(torch.ones(d_model))

#     def forward(self, x):
#         norm_x = x.norm(2, dim=-1, keepdim=True) / (x.shape[-1] ** 0.5)
#         return self.scale * x / (norm_x + self.eps)


# # -------------------------------------------------------------
# # Rotary Positional Embeddings (RoPE)
# # -------------------------------------------------------------
# def _build_rope_cache(seq_len: int, head_dim: int, device, dtype, rope_freq = 10000):
#     """Pre‑compute cos/sin caches for Rotary Positional Embeddings."""
#     inv_freq = 1.0 / (rope_freq ** (torch.arange(0, head_dim, 2, device=device, dtype=dtype) / head_dim))
#     t = torch.arange(seq_len, device=device, dtype=dtype)
#     freqs = torch.einsum("i,j->ij", t, inv_freq)  # (S, D/2)
#     emb = torch.cat([freqs, freqs], dim=-1)  # (S, D)
#     cos = emb.cos()[None, None, :, :]  # (1,1,S,D)
#     sin = emb.sin()[None, None, :, :]
#     return cos, sin


# def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
#     """Apply RoPE to a (B,H,S,D) tensor."""
#     x1 = x[..., ::2]
#     x2 = x[..., 1::2]
#     x_rot = torch.stack((-x2, x1), dim=-1).reshape_as(x)
#     return x * cos + x_rot * sin


# # -------------------------------------------------------------
# # Multi‑head Self‑Attention with integrated RoPE
# # -------------------------------------------------------------
# class RoPEMultiheadAttention(nn.Module):
#     def __init__(self, d_model: int, nhead: int, dropout: float = 0.1):
#         super().__init__()
#         assert d_model % nhead == 0, "d_model must be divisible by nhead"
#         self.d_model = d_model
#         self.nhead = nhead
#         self.head_dim = d_model // nhead
#         assert self.head_dim % 2 == 0, "d_model // nhead must be divisible by 2"

#         self.q_proj = nn.Linear(d_model, d_model)
#         self.k_proj = nn.Linear(d_model, d_model)
#         self.v_proj = nn.Linear(d_model, d_model)
#         self.out_proj = nn.Linear(d_model, d_model)
#         self.dropout = nn.Dropout(dropout)

#         # RoPE cache (populated lazily for max sequence length seen on‑the‑fly)
#         self.register_buffer("_cached_cos", None, persistent=False)
#         self.register_buffer("_cached_sin", None, persistent=False)
#         self._seq_cache_len = 0

#     def _update_rope_cache(self, seq_len: int, device, dtype):
#         if seq_len > self._seq_cache_len:
#             self._cached_cos, self._cached_sin = _build_rope_cache(seq_len, self.head_dim, device=device, dtype=dtype)
#             self._seq_cache_len = seq_len

#     def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None, key_padding_mask: torch.BoolTensor | None = None):
#         # x: (B, S, D)
#         bsz, seq_len, _ = x.size()
#         device, dtype = x.device, x.dtype

#         # project to queries/keys/values & reshape for heads
#         q = self.q_proj(x).reshape(bsz * self.nhead, seq_len, self.head_dim)
#         k = self.k_proj(x).reshape(bsz * self.nhead, seq_len, self.head_dim)
#         v = self.v_proj(x).reshape(bsz * self.nhead, seq_len, self.head_dim)

#         # update RoPE cache if needed & apply RoPE to q/k
#         self._update_rope_cache(seq_len, device, dtype)
#         cos, sin = self._cached_cos[..., :seq_len, :], self._cached_sin[..., :seq_len, :]
#         q = _apply_rope(q, cos, sin)
#         k = _apply_rope(k, cos, sin)

#         # Make a single attention mask that combines padding and causality
#         final_mask = None                         # (will stay None if no masks at all)

#         # 1) causal / attention-supplied mask (already additive, float)
#         if attn_mask is not None:                 # attn_mask : (S, S) additive
#             final_mask = attn_mask[None, None, :, :]

#         # 2) key-padding mask  (True == ignore)
#         if key_padding_mask is not None:
#             pad_add = torch.zeros((bsz, 1, 1, seq_len), dtype=q.dtype, device=q.device).masked_fill_(key_padding_mask[:, None, None, :], float('-inf'))
#             final_mask = pad_add if final_mask is None else final_mask + pad_add

#         # 3) broadcast heads → (B*H, S, S)
#         if final_mask is not None:
#             final_mask = final_mask.expand(bsz, self.nhead, seq_len, seq_len).reshape(bsz * self.nhead, seq_len, seq_len)

#         # 4) scaled-dot-product attention
#         dp = self.dropout.p if self.training else 0.0
#         context = F.scaled_dot_product_attention(q, k, v, attn_mask=final_mask, dropout_p=dp, is_causal=False)

#         # Merge heads back to (B,S,D)
#         context = context.reshape(bsz, self.nhead, seq_len, self.head_dim).transpose(1, 2).reshape(bsz, seq_len, self.d_model)
#         return self.out_proj(context)


# # --------------------------------------------------------------
# # Compressed query Multi‑head Self‑Attention with integrated RoPE
# # --------------------------------------------------------------
# class CompressMultiheadAttention(nn.Module):
#     """
#     Self-attention where the *queries* are a learned, fixed embedding bank
#     whose length is a constant fraction (1/8 here) of the token sequence.

#     Forward signature
#     -----------------
#     x       : (B, S, D)
#     num_q   : (B,)  – number of queries to use **per example**
#     kpad    : (B, S) optional key padding mask (True == pad)
#     returns : (B, max(num_q), D)
#     """
#     def __init__(self, d_model: int, nhead: int, max_q: int,
#                  dropout: float = 0.1):
#         super().__init__()
#         assert d_model % nhead == 0
#         self.d_model   = d_model
#         self.nhead     = nhead
#         self.head_dim  = d_model // nhead
#         self.max_q     = max_q

#         # learned query bank
#         self.q_emb = nn.Embedding(max_q, d_model)

#         self.k_proj  = nn.Linear(d_model, d_model)
#         self.v_proj  = nn.Linear(d_model, d_model)
#         self.out_proj = nn.Linear(d_model, d_model)
#         self.dropout = nn.Dropout(dropout)

#         # RoPE cache (non-persistent so it doesn’t bloat the state-dict)
#         self.register_buffer("_rope_cos", None, persistent=False)
#         self.register_buffer("_rope_sin", None, persistent=False)
#         self._rope_cached_len = 0

#     @torch.no_grad()
#     def _update_rope_cache(self, seq_len: int, device, dtype):
#         if seq_len > self._rope_cached_len:
#             cos, sin = _build_rope_cache(seq_len, self.head_dim, device=device, dtype=dtype)
#             self._rope_cos, self._rope_sin = cos, sin
#             self._rope_cached_len = seq_len


#     def forward(self, x: torch.Tensor, num_q: torch.LongTensor, key_padding_mask: torch.BoolTensor | None = None):
#         B, S, _ = x.shape
#         device, dtype = x.device, x.dtype

#         # (1) How many queries do we actually need this batch?
#         Nq_max = num_q.max()          # scalar python int

#         # (2) Slice the learned bank to [0 … Nq_max-1] and broadcast to batch
#         q = self.q_emb.weight[:Nq_max]                   # (Nq_max, D)
#         q = q.unsqueeze(0).expand(B, -1, -1)             # (B,Nq_max,D)
#         q = q.view(B, Nq_max, self.nhead, self.head_dim) # (B,Nq_max,H,Dh)
#         q = q.transpose(1, 2)                            # (B,H,Nq_max,Dh)

#         # (3) Keys / values from tokens
#         k = self.k_proj(x).view(B, S, self.nhead, self.head_dim).transpose(1, 2)
#         v = self.v_proj(x).view(B, S, self.nhead, self.head_dim).transpose(1, 2)

#         # (4) Rotary positional embedding on keys
#         self._update_rope_cache(S, device, dtype)
#         cos = self._rope_cos[..., :S, :]
#         sin = self._rope_sin[..., :S, :]
#         k = _apply_rope(k, cos, sin)  # (B,H,S,Dh)

#         # (5) Masks -----------------------------------------------------------------
#         #   – key padding: (B,S)  -> (B,1,1,S)
#         #   – query padding: build (B,1,Nq_max,1) where True means “ignore”
#         attn_mask = None
#         if key_padding_mask is not None:
#             attn_mask = key_padding_mask[:, None, None, :]   # broadcast-able
#         qpad_mask = (torch.arange(Nq_max, device=device).unsqueeze(0) >= num_q.unsqueeze(1))    # (B,Nq_max)
#         qpad_mask = qpad_mask[:, None, :, None]              # (B,1,Nq_max,1)

#         # (6) F.used SDPA – will fuse scale/softmax/dropout/MatMul `attn_mask` argument must have shape (B*H, Nq_max, S)
#         if attn_mask is not None or qpad_mask.any():
#             additive = torch.zeros((B, 1, Nq_max, S), device=device, dtype=dtype)  # merge the two masks into a single additive mask of shape (B,1,Nq,S)
#             if attn_mask is not None:
#                 additive = additive.masked_fill(attn_mask, float('-inf'))
#             additive = additive.masked_fill(qpad_mask, float('-inf'))
#         else:
#             additive = None

#         # reshape to (B*H, …) because SDPA expects Q,K,V as (B*H, L, Dh)
#         q  = q.reshape(B * self.nhead, Nq_max, self.head_dim)
#         k  = k.reshape(B * self.nhead, S, self.head_dim)
#         v  = v.reshape(B * self.nhead, S, self.head_dim)

#         if additive is not None:
#             additive = additive.expand(B, self.nhead, Nq_max, S).reshape(B * self.nhead, Nq_max, S)

#         dp = self.dropout.p if self.training else 0.0
#         attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=additive, dropout_p=dp, is_causal=False)   # (B*H, Nq_max, Dh)

#         # (7) Merge heads and drop padded queries
#         attn_out = attn_out.reshape(B, self.nhead, Nq_max, self.head_dim).transpose(1, 2)  # (B,Nq_max,H,Dh)
#         attn_out = attn_out.reshape(B, Nq_max, self.d_model)

#         # zero-out padded rows to keep them innocuous
#         attn_out = attn_out.masked_fill(qpad_mask.squeeze().unsqueeze(-1), 0.0)
#         return self.out_proj(attn_out), qpad_mask.squeeze()




# # -------------------------------------------------------------
# # Transformer Encoder Layer ‑ Pre‑Norm + RMSNorm + RoPE MHA
# # -------------------------------------------------------------
# class TransformerLayer(nn.Module):
#     def __init__(self, d_model, nhead, dim_feedforward, dropout):
#         super().__init__()

#         # Initialize the self attention and the two linear layers
#         self.self_attn = RoPEMultiheadAttention(d_model, nhead, dropout=dropout)
#         self.linear1 = nn.Linear(d_model, dim_feedforward)
#         self.linear2 = nn.Linear(dim_feedforward, d_model)

#         # Initialize the dropout and the activation
#         self.dropout1 = nn.Dropout(dropout)
#         self.dropout2 = nn.Dropout(dropout)
#         self.dropout3 = nn.Dropout(dropout)
#         self.gelu = nn.GELU()

#         # Initialize the normalization layers
#         self.norm1 = RMSNorm(d_model)
#         self.norm2 = RMSNorm(d_model)

#     def forward(self, x, causal_mask=None, key_padding_mask=None):
#         attended = self.self_attn(self.norm1(x), causal_mask, key_padding_mask)
#         residual = x + self.dropout1(attended)
#         forward = self.linear2(self.dropout2(self.gelu(self.linear1(self.norm2(residual)))))
#         return residual + self.dropout3(forward)


# # -------------------------------------------------------------
# # Final Encoder layer with compressed queries
# # -------------------------------------------------------------
# class FinalTransformerLayer(nn.Module):
#     def __init__(self, d_model, nhead, compress_ratio, dim_feedforward, dropout, max_length, do_ff = True):
#         super().__init__()
#         self.do_ff = do_ff
#         self.max_length = max_length

#         # Initialize the self attention, the norm layer, and the activation
#         self.self_attn = CompressMultiheadAttention(d_model, nhead, max_length//compress_ratio, dropout=dropout)
#         self.norm1 = RMSNorm(d_model)
#         self.dropout1 = nn.Dropout(dropout)

#         # if we do a feed forward, initialize it
#         if do_ff:
#             self.linear1 = nn.Linear(d_model, dim_feedforward)
#             self.linear2 = nn.Linear(dim_feedforward, d_model)
#             self.dropout2 = nn.Dropout(dropout)
#             self.dropout3 = nn.Dropout(dropout)
#             self.gelu = nn.GELU()
#             self.norm2 = RMSNorm(d_model)


#     def forward(self, x, num_q, key_padding_mask=None):
#         """
#         A forward pass on the last layer
#         --Args--
#             x: FloatTensor [B, S, d_model]
#             num_q: LongTensor [B]
#             key_padding_mask: BoolTensor [B, S]
#         --Returns--
#             attended: FloatTensor [B, Nq_max, d_model]
#             qpad_mask: BoolTensor [B, Nq_max]
#         """
#         # Get the shape and number of queries
#         normed = self.norm1(x)

#         # get the attention
#         attended, qpad_mask = self.self_attn(normed, num_q, key_padding_mask)
#         attended = self.dropout1(attended)

#         # If we have a final ff, apply it
#         if self.do_ff:
#             forward = self.linear2(self.dropout2(self.gelu(self.linear1(self.norm2(attended)))))
#             attended = attended + self.dropout3(forward)

#         return attended, qpad_mask



# # -------------------------------------------------------------
# #  Decoder layer for an encoder–decoder Transformer
# # -------------------------------------------------------------
# def generate_causal_mask(seq_len: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
#     mask = torch.full((seq_len, seq_len), float("-inf"), device=device, dtype=dtype)
#     return torch.triu(mask, diagonal=1) # keep diag = 0


# class TransformerDecoderLayer(nn.Module):
#     def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float = 0.1):
#         super().__init__()

#         # Self attention and cross attention
#         self.self_attn = RoPEMultiheadAttention(d_model, nhead, dropout=dropout)
#         self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)

#         # Feed-forward network
#         self.linear1 = nn.Linear(d_model, dim_feedforward)
#         self.linear2 = nn.Linear(dim_feedforward, d_model)
#         self.gelu = nn.GELU()

#         # Dropouts
#         self.dropout1 = nn.Dropout(dropout)
#         self.dropout2 = nn.Dropout(dropout)
#         self.dropout3 = nn.Dropout(dropout)
#         self.dropout4 = nn.Dropout(dropout)

#         # Pre-norm RMSNorms (one per sub-layer)
#         self.norm1 = RMSNorm(d_model)
#         self.norm2 = RMSNorm(d_model)
#         self.norm3 = RMSNorm(d_model)

#     def forward(self, x: torch.Tensor, cross: torch.Tensor,
#                 x_key_padding_mask: torch.BoolTensor | None = None, cross_key_padding_mask: torch.BoolTensor | None = None,
#     ):
#         """
#         x: decoded tokens
#         cross: encoded representation
#         """
#         T = x.size(1)
#         x_mask = generate_causal_mask(T, x.device, dtype=x.dtype)

#         # self attention sub-layer
#         residual = x
#         x = self.norm1(x)
#         x = self.self_attn(x, attn_mask=x_mask, key_padding_mask=x_key_padding_mask)
#         x = residual + self.dropout1(x)

#         # cross attention sub-layer
#         residual = x
#         q = self.norm2(x)
#         x, _ = self.cross_attn(q, cross, cross, key_padding_mask=cross_key_padding_mask)
#         x = residual + self.dropout2(x)

#         # FF network
#         residual = x
#         x = self.norm3(x)
#         x = self.linear2(self.dropout3(self.gelu(self.linear1(x))))
#         x = residual + self.dropout4(x)

#         return x



# ######################################################################
# ############################# Models #################################
# ######################################################################


# class IdeaEncoder(nn.Module):
#     def __init__(self, d_model, vocab_size, nhead, dim_feedforward, dropout, n_layers, compress_ratio, max_length, do_ff, embedding = None):
#         super().__init__()

#         # Initialize the embedding matrix
#         if embedding is None:
#             self.embedding = nn.Embedding(vocab_size, d_model)
#         else:
#             self.embedding = embedding
#         self.compress_ratio = compress_ratio
#         self.max_length = max_length

#         # Initialize the layers and the final layer
#         self.layers = nn.ModuleList([TransformerLayer(d_model, nhead, dim_feedforward, dropout) for _ in range(n_layers)])
#         self.final_layer = FinalTransformerLayer(d_model, nhead, compress_ratio, dim_feedforward, dropout, max_length, do_ff)

#     def forward(self, tokens, key_padding_mask):
#         """
#         A forward pass through the encoder.
#         --Args--
#             tokens: LongTensor [B, S]
#             key_padding_mask: BoolTensor [B, S]
#         --Returns--
#             x: FloatTensor [B, S//compress_ratio, d_model]
#             qpad_mask: BoolTensor [B, Nq_max]
#         """
#         # get the number of tokens and convert key padding mask to -inf and 0
#         num_tokens = torch.sum(~key_padding_mask, dim=1)
#         num_q = num_tokens // self.compress_ratio

#         # Get the embeddings of the tokens
#         x = self.embedding(tokens)

#         # Loop through the layers, including the final layer
#         for layer in self.layers:
#             x = layer(x, None, key_padding_mask)
#         x, qpad_mask = self.final_layer(x, num_q, key_padding_mask)

#         # return your embedding
#         return x, qpad_mask


# class IdeaRVQ(nn.Module):
#     def __init__(self, dim: int, codebook_size: int, num_quantizers: int, decay: float = 0.99, eps: float = 1e-5):
#         super().__init__()
#         # Initialize the hyperparameters
#         self.dim = dim
#         self.codebook_size = codebook_size
#         self.num_quantizers = num_quantizers
#         self.decay = decay
#         self.eps = eps

#         # Stack M independent codebooks: (M, K, D)
#         self.embeddings = nn.Parameter(torch.randn(num_quantizers, codebook_size, dim) / dim**0.5, requires_grad=False)
#         self.register_buffer("ema_cluster_size", torch.zeros(num_quantizers, codebook_size))
#         self.register_buffer("ema_codebook", self.embeddings.data.clone())


#     @staticmethod
#     def _compute_distances(x: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
#         # Get the norms of x and e
#         x_norm = x.pow(2).sum(-1, keepdim=True)
#         e_norm = codebook.pow(2).sum(-1, keepdim=True).T

#         # return the calculated distances
#         return x_norm + e_norm - 2 * x @ codebook.T

#     def _update_ema_codebook(self, indices, pad_mask, residual, level):
#         # If training, do the following update with no grad
#         if self.training:
#             with torch.no_grad():
#                 one_hot = F.one_hot(indices.clamp(min=0), self.codebook_size).type_as(residual)
#                 one_hot[pad_mask] = 0                  # ignore padding

#                 # batch stats
#                 batch_count = one_hot.sum(0)           # (K,)
#                 batch_sum   = one_hot.T @ residual      # (K, D)

#                 # update buffers
#                 self.ema_cluster_size[level] = self.decay * self.ema_cluster_size[level] + (1 - self.decay) * batch_count
#                 self.ema_codebook[level] = self.decay * self.ema_codebook[level] + (1 - self.decay) * batch_sum

#                 # normalise to get new codebook
#                 n = self.ema_cluster_size[level].sum()

#                 # Laplace smoothing to keep rarely-used codes from blowing up
#                 cluster_size = (self.ema_cluster_size[level] + self.eps) / (n + self.codebook_size * self.eps) * n
#                 self.embeddings.data[level] = self.ema_codebook[level] / cluster_size.unsqueeze(1)


#     def forward(self, z_e: torch.Tensor, qpad_mask: torch.Tensor):
#         # get the shape of the input, flatten it, and get the residual
#         B, T, D = z_e.shape
#         z_e_flat = z_e.reshape(-1, self.dim)               # (N, D)
#         residual = z_e_flat                                # running residual
#         pad_mask = qpad_mask.view(-1).bool()               # (N,) padding vectors
#         valid_mask = ~pad_mask                             # (N,) non-padding vectors

#         # initialize the quantized total, the commmitment loss total, and all indicies
#         q_total = torch.zeros_like(z_e_flat)
#         commitment_loss_total = torch.tensor(0.0, device=z_e.device)
#         all_indices = []

#         # Loop through the quantizer levels and get the codebook
#         for m in range(self.num_quantizers):
#             codebook = self.embeddings[m]                  # (K, D)

#             # nearest neighbor search, get index of closest codebook, and reocrd indices
#             dists = self._compute_distances(residual, codebook)
#             indices = torch.argmin(dists, dim=-1)          # (N,)
#             q_m = codebook[indices]                        # (N, D)
#             q_m[pad_mask] = 0
#             indices[pad_mask] = -1
#             all_indices.append(indices)

#             # get the commitment loss
#             if valid_mask.any():
#                 commitment_loss_total += F.mse_loss(residual[valid_mask], q_m.detach()[valid_mask])

#             # Update the current vector quantization, calculate the residual, and update the codebook
#             self._update_ema_codebook(indices, pad_mask, residual, m)
#             q_total = q_total + q_m
#             residual = residual - q_m

#         # straight-through estimator
#         q_total[pad_mask] = z_e_flat[pad_mask] # Ignore quantization of padding vectors
#         quantized_st = z_e_flat + (q_total - z_e_flat).detach()
#         quantized_st = quantized_st.view((B,T,D))

#         # Get the indices in the right format and return everything
#         all_indices = torch.stack(all_indices, dim=0).transpose(0, 1).view(B, T, self.num_quantizers)
#         return quantized_st, all_indices, commitment_loss_total / self.num_quantizers



# class IdeaDecoder(nn.Module):
#     def __init__(self, d_model, vocab_size, nhead, dim_feedforward, dropout, n_layers, embedding = None, extra_encoding = False):
#         super().__init__()

#         if embedding is None:
#             self.embedding = nn.Embedding(vocab_size, d_model)
#         else:
#             self.embedding = embedding

#         # Initialize bot the encoder and the decoder
#         self.encoder = nn.ModuleList([TransformerLayer(d_model, nhead, dim_feedforward, dropout) for _ in range(n_layers)])
#         self.decoder = nn.ModuleList([TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout) for _ in range(n_layers)])
#         self.extra_encoding = extra_encoding

#     def forward(self, tokens, memory, tokens_key_padding_mask, compressed_key_padding_mask):
#         # Run the memory through the encoder
#         if self.extra_encoding:
#             for layer in self.encoder:
#                 memory = layer(memory, key_padding_mask=compressed_key_padding_mask)

#         # Run the targets through the decoder
#         x = self.embedding(tokens)
#         for layer in self.decoder:
#             x = layer(x, memory, tokens_key_padding_mask, compressed_key_padding_mask)

#         # Return the output
#         return x


# class IdeaCodebook(nn.Module):
#     def __init__(self, d_model, compress_ratio, vocab_size, codebook_size, codebook_levels, nhead, dim_feedforward, dropout, n_layers, decay, eps, max_length = 512, do_ff = True, share_embedding = True, extra_encoding = False):
#         super().__init__()

#         # Initialize the hyperparaeters
#         self.share_embedding = share_embedding
#         self.compress_ratio = compress_ratio
#         self.max_length = max_length

#         # If the embedding is shared, initialize it, otherwise, make it none
#         if self.share_embedding:
#             self.embedding = nn.Embedding(vocab_size, d_model)
#         else:
#             self.embedding = None

#         # Initialize the encoder, quantizer, and decoder
#         self.encoder = IdeaEncoder(d_model, vocab_size, nhead, dim_feedforward, dropout, n_layers, compress_ratio, max_length, do_ff, self.embedding)
#         self.quantizer = IdeaRVQ(d_model, codebook_size, codebook_levels, decay, eps)
#         self.decoder = IdeaDecoder(d_model, vocab_size, nhead, dim_feedforward, dropout, n_layers, self.embedding, extra_encoding)

#         # Initialize the final projection and logit scale
#         self.linear_proj = nn.Linear(d_model, vocab_size, bias=False)
#         self.register_buffer("logit_scale", torch.tensor(d_model ** -0.5))


#     def forward(self, tokens, tokens_key_padding_mask):
#         # Take the tokens and mask and pass them through the encoder
#         compressed, qpad_mask = self.encoder(tokens, tokens_key_padding_mask)

#         # Quantize the compressed embeddings with your quantizer
#         quantized, indices, commitment_loss = self.quantizer(compressed, qpad_mask)

#         # Decode your output
#         decoded = self.decoder(tokens, quantized, tokens_key_padding_mask, qpad_mask)

#         # Return decoded logits, indices, and your commitment loss
#         logits = self.linear_proj(decoded) * self.logit_scale
#         return logits, indices, commitment_loss




