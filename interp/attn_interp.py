"""Improvement 2: self-attention interpolation.

When a middle frame is denoised it only sees the blended latent, so the UNet
invents textures that belong to neither input. Here the two endpoint latents
are denoised in the same batch as the frames, and in every self-attention
layer of the UNet a frame at position ``alpha`` attends to its own tokens *and*
to the tokens of both endpoints (same layer, same timestep):

    softmax over [K_self ; K_1 ; K_2] with log-weights
        log(1 - mix),  log(mix * (1 - alpha)),  log(mix * alpha)

i.e. a mixture of attending to itself, to image 1 and to image 2, weighted by
``mix`` and by the frame's position. ``mix = 0`` is plain self-attention.

The log-weights are added to the attention scores through one extra query/key
channel (q gets a 1, k gets bias/scale), so PyTorch's memory-efficient SDPA
kernel can still be used (no L x 3L score matrix is materialised).

Batch layout expected while active: ``G`` groups (1 without CFG, 2 with:
cond then uncond), each ``[end1, end2, frame_1 .. frame_n]``.
"""
import math
from functools import partial

import torch
import torch.nn.functional as F
from einops import rearrange

from ldm.modules.attention import BasicTransformerBlock

_PAD = 8  # extra channels, so the head dim stays a multiple of 8


class AttnInterp:
    def __init__(self, unet, mix=0.5, eps=1e-4):
        self.blocks = [m for m in unet.modules() if isinstance(m, BasicTransformerBlock)]
        self.mix = mix
        self.eps = eps
        self.alphas = None  # positions of the frames in the current batch; None = inactive

    def __enter__(self):
        for b in self.blocks:
            b.attn1.forward = partial(self._forward, b.attn1)
        return self

    def __exit__(self, *exc):
        for b in self.blocks:
            del b.attn1.forward  # back to the class method
        self.alphas = None

    def _forward(self, attn, x, context=None, mask=None):
        if self.alphas is None or context is not None or mask is not None or self.mix <= 0:
            return type(attn).forward(attn, x, context=context, mask=mask)
        n = len(self.alphas)
        m = n + 2
        B, N, _ = x.shape
        G = B // m
        assert G * m == B, f"batch {B} is not a multiple of 2 + {n} frames"
        h = attn.heads
        q, k, v = (rearrange(f(x), 'b n (h d) -> b h n d', h=h) for f in (attn.to_q, attn.to_k, attn.to_v))
        d = q.shape[-1]
        q, k, v = (t.view(G, m, h, N, d) for t in (q, k, v))

        out = torch.empty_like(q)
        ends = (t[:, :2].reshape(G * 2, h, N, d) for t in (q, k, v))  # 4-D, or SDPA falls back to the math kernel
        out[:, :2] = F.scaled_dot_product_attention(*ends).view(G, 2, h, N, d)  # endpoints: plain

        scale = d ** -0.5
        k_ref = torch.cat([k[:, 0], k[:, 1]], dim=-2)  # (G, h, 2N, d)
        v_ref = torch.cat([v[:, 0], v[:, 1]], dim=-2)
        one = q.new_ones(G, h, N, 1)
        zq = q.new_zeros(G, h, N, _PAD - 1)
        zk = q.new_zeros(G, h, 3 * N, _PAD - 1)
        zv = q.new_zeros(G, h, 3 * N, _PAD)
        for j, a in enumerate(self.alphas):
            w = (1 - self.mix, self.mix * (1 - a), self.mix * a)
            bias = torch.cat([q.new_full((N,), math.log(max(wi, self.eps)) / scale) for wi in w])
            kk = torch.cat([k[:, 2 + j], k_ref], dim=-2)
            vv = torch.cat([v[:, 2 + j], v_ref], dim=-2)
            q_aug = torch.cat([q[:, 2 + j], one, zq], dim=-1)
            k_aug = torch.cat([kk, bias.view(1, 1, -1, 1).expand(G, h, -1, 1), zk], dim=-1)
            v_aug = torch.cat([vv, zv], dim=-1)
            out[:, 2 + j] = F.scaled_dot_product_attention(q_aug, k_aug, v_aug, scale=scale)[..., :d]
        out = rearrange(out.view(B, h, N, d), 'b h n d -> b n (h d)')
        return attn.to_out(out)
