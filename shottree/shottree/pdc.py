"""Position-decoupled context (PDC) for OmniGen2.

Why OmniGen2 copies earlier shots
---------------------------------
OmniGen2's Omni-RoPE gives every image (each reference and the output) its own
identity offset on axis 0, but the two spatial axes (row, col) restart at 0 for every
image. An output token at (r, c) and a reference token at the same (r, c) therefore
have zero relative spatial offset, so attention favours the spatially aligned
reference token. This is what makes editing consistent ("keep everything where it
is") and it is exactly why an earlier story shot passed as a reference is reproduced
layout-for-layout.

The change
----------
For *context* references only (generated earlier shots; character references are
untouched), shift their spatial coordinates by the output image size,

    row' = row + H_out,   col' = col + W_out,

so that no context token is spatially aligned with any output token. Appearance can
still be retrieved through content similarity; only the positional shortcut to copy
the layout is removed. No extra computation, no training.

Usage: install(pipe); before each call set pipe.transformer.rope_embedder._ctx_start
to the index of the first context image (= number of character references), or None.
"""
from __future__ import annotations

import types

import torch
from einops import repeat


def install(pipe) -> None:
    rope = pipe.transformer.rope_embedder
    rope._ctx_start = None
    rope._orig_forward = rope.forward
    rope.forward = types.MethodType(_forward, rope)


def set_context(pipe, ctx_start) -> None:
    pipe.transformer.rope_embedder._ctx_start = ctx_start


def _forward(self, freqs_cis, attention_mask, l_effective_ref_img_len, l_effective_img_len,
             ref_img_sizes, img_sizes, device):
    ctx_start = getattr(self, "_ctx_start", None)
    if ctx_start is None:
        return self._orig_forward(freqs_cis, attention_mask, l_effective_ref_img_len, l_effective_img_len,
                                  ref_img_sizes, img_sizes, device)
    batch_size = len(attention_mask)
    p = self.patch_size
    encoder_seq_len = attention_mask.shape[1]
    l_effective_cap_len = attention_mask.sum(dim=1).tolist()
    seq_lengths = [c + sum(r) + n for c, r, n in zip(l_effective_cap_len, l_effective_ref_img_len, l_effective_img_len)]
    max_seq_len = max(seq_lengths)
    max_ref_img_len = max([sum(r) for r in l_effective_ref_img_len])
    max_img_len = max(l_effective_img_len)
    position_ids = torch.zeros(batch_size, max_seq_len, 3, dtype=torch.int32, device=device)

    for i, (cap_seq_len, seq_len) in enumerate(zip(l_effective_cap_len, seq_lengths)):
        position_ids[i, :cap_seq_len] = repeat(torch.arange(cap_seq_len, dtype=torch.int32, device=device), "l -> l 3")
        pe_shift = cap_seq_len
        pe_shift_len = cap_seq_len
        H_out, W_out = img_sizes[i]
        H_out_t, W_out_t = H_out // p, W_out // p
        if ref_img_sizes[i] is not None:
            for k, (ref_img_size, ref_img_len) in enumerate(zip(ref_img_sizes[i], l_effective_ref_img_len[i])):
                H, W = ref_img_size
                rh, rw = H // p, W // p
                assert rh * rw == ref_img_len
                row_ids = repeat(torch.arange(rh, dtype=torch.int32, device=device), "h -> h w", w=rw).flatten()
                col_ids = repeat(torch.arange(rw, dtype=torch.int32, device=device), "w -> h w", h=rh).flatten()
                if k >= ctx_start:                       # context image: no spatial alignment with the output
                    row_ids = row_ids + H_out_t
                    col_ids = col_ids + W_out_t
                position_ids[i, pe_shift_len:pe_shift_len + ref_img_len, 0] = pe_shift
                position_ids[i, pe_shift_len:pe_shift_len + ref_img_len, 1] = row_ids
                position_ids[i, pe_shift_len:pe_shift_len + ref_img_len, 2] = col_ids
                pe_shift += max(rh, rw)
                pe_shift_len += ref_img_len
        row_ids = repeat(torch.arange(H_out_t, dtype=torch.int32, device=device), "h -> h w", w=W_out_t).flatten()
        col_ids = repeat(torch.arange(W_out_t, dtype=torch.int32, device=device), "w -> h w", h=H_out_t).flatten()
        assert pe_shift_len + l_effective_img_len[i] == seq_len
        position_ids[i, pe_shift_len:seq_len, 0] = pe_shift
        position_ids[i, pe_shift_len:seq_len, 1] = row_ids
        position_ids[i, pe_shift_len:seq_len, 2] = col_ids

    freqs_cis = self._get_freqs_cis(freqs_cis, position_ids)
    cap_freqs_cis = torch.zeros(batch_size, encoder_seq_len, freqs_cis.shape[-1], device=device, dtype=freqs_cis.dtype)
    ref_img_freqs_cis = torch.zeros(batch_size, max_ref_img_len, freqs_cis.shape[-1], device=device, dtype=freqs_cis.dtype)
    img_freqs_cis = torch.zeros(batch_size, max_img_len, freqs_cis.shape[-1], device=device, dtype=freqs_cis.dtype)
    for i, (cap_seq_len, ref_img_len, img_len, seq_len) in enumerate(
            zip(l_effective_cap_len, l_effective_ref_img_len, l_effective_img_len, seq_lengths)):
        cap_freqs_cis[i, :cap_seq_len] = freqs_cis[i, :cap_seq_len]
        ref_img_freqs_cis[i, :sum(ref_img_len)] = freqs_cis[i, cap_seq_len:cap_seq_len + sum(ref_img_len)]
        img_freqs_cis[i, :img_len] = freqs_cis[i, cap_seq_len + sum(ref_img_len):cap_seq_len + sum(ref_img_len) + img_len]
    return cap_freqs_cis, ref_img_freqs_cis, img_freqs_cis, freqs_cis, l_effective_cap_len, seq_lengths
