"""
CascadedViT-ESHA: CascadedViT with ESHA replacing CascadedGroupAttention.

ESHA (Efficient Single Head Attention) is from:
  MicroViT: A Vision Transformer with Low Complexity Self Attention for Edge Device
  Setyawan et al., ISCAS 2025, arXiv:2502.05800

Key differences from baseline CascadedViT:
- CascadedGroupAttention (multi-head, cascaded, 1x1 PWConv for QKV)
    → ESHA (single-head, 3x3 group conv for Q/K/V only, U truly bypasses)
- CFFN and all other components are unchanged.

Channel allocation inside ESHA:
  Q : key_dim                          (query)
  K : key_dim                          (key)
  V : v_dim  = int(attn_ratio*key_dim) (value)
  U : u_dim  = dim - 2*key_dim - v_dim (true bypass: taken directly from input x,
                                         never processed by qkv_proj)

  qkv_dim = 2*key_dim + v_dim  (only these channels pass through the 3x3 conv)
"""
import torch

from .cascadedvit import (
    Conv2d_BN, BN_Linear, PatchMerging, Residual, FFN, CFFN,
)


class ESHA(torch.nn.Module):
    """Efficient Single Head Attention (MicroViT, ISCAS 2025).

    Replaces CascadedGroupAttention. Uses a single 3x3 group conv to extract
    local Q/K/V from all input channels. U channels are taken directly from
    the input (true bypass) — they never pass through qkv_proj.

    Args:
        dim (int): Input channel count.
        key_dim (int): Q and K channel count. Default: 16.
        attn_ratio (float): v_dim = int(attn_ratio * key_dim). Default: 1.0.
        resolution (int): Spatial size of the (windowed) input. Default: 7.
        sr_ratio (int): Spatial reduction ratio applied to K and V. Default: 1.
    """

    def __init__(self, dim: int, key_dim: int = 16, attn_ratio: float = 1.0,
                 resolution: int = 7, sr_ratio: int = 1):
        super().__init__()
        self.key_dim = key_dim
        self.scale = key_dim ** -0.5
        self.sr_ratio = sr_ratio

        self.v_dim = int(attn_ratio * key_dim)
        self.qkv_dim = 2 * key_dim + self.v_dim  # channels that enter the conv
        self.u_dim = dim - self.qkv_dim           # true bypass channels
        assert self.u_dim > 0, (
            f"u_dim must be positive: dim={dim}, key_dim={key_dim}, "
            f"attn_ratio={attn_ratio}, v_dim={self.v_dim}"
        )

        # 3x3 grouped conv: projects all dim input channels → qkv_dim outputs.
        # U channels are NOT in the output — they are sliced directly from x.
        # groups=key_dim divides both dim and qkv_dim for all standard configs.
        self.qkv_proj = Conv2d_BN(
            dim, self.qkv_dim, ks=3, pad=1, groups=key_dim, resolution=resolution)

        # Optional depthwise stride-SR conv to reduce K/V token length
        if sr_ratio > 1:
            kv_dim = key_dim + self.v_dim
            self.sr = Conv2d_BN(
                kv_dim, kv_dim, ks=sr_ratio, stride=sr_ratio,
                pad=0, groups=kv_dim, resolution=resolution)

        # Output projection: Cat(attention_out, GELU(U_bypass)) → dim
        self.proj = Conv2d_BN(
            self.v_dim + self.u_dim, dim,
            bn_weight_init=0, resolution=resolution)
        self.act_u = torch.nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape

        # Project all channels to Q/K/V; U bypasses the conv entirely
        qkv = self.qkv_proj(x)                          # [B, qkv_dim, H, W]
        q, k, v = qkv.split(
            [self.key_dim, self.key_dim, self.v_dim], dim=1)
        u = x[:, self.qkv_dim:, :, :]                   # [B, u_dim, H, W] — true bypass

        # Spatial reduction on K and V (reduces the N' token count)
        if self.sr_ratio > 1:
            kv = self.sr(torch.cat([k, v], dim=1))
            k, v = kv.split([self.key_dim, self.v_dim], dim=1)

        # Single-head scaled dot-product attention
        q = q.flatten(2)                                 # B, key_dim, H*W
        k = k.flatten(2)                                 # B, key_dim, N'
        v = v.flatten(2)                                 # B, v_dim,  N'
        attn = (q.transpose(-2, -1) @ k) * self.scale   # B, H*W, N'
        attn = attn.softmax(dim=-1)
        a = (v @ attn.transpose(-2, -1)).view(B, self.v_dim, H, W)

        # Merge attention result with GELU-activated bypass channels
        return self.proj(torch.cat([a, self.act_u(u)], dim=1))


class LocalESHAAttention(torch.nn.Module):
    """Window-partitioned ESHA attention (mirrors LocalWindowAttention).

    Applies ESHA within non-overlapping windows of size window_resolution x
    window_resolution. Falls back to global attention when the input is
    smaller than or equal to the window size.

    Args:
        dim (int): Input channel count.
        key_dim (int): Q and K channel count.
        attn_ratio (float): Value dimension multiplier (v_dim = attn_ratio * key_dim).
        resolution (int): Full input spatial resolution.
        window_resolution (int): Window size for local attention.
        sr_ratio (int): Spatial reduction ratio inside ESHA.
    """

    def __init__(self, dim: int, key_dim: int = 16, attn_ratio: float = 1.0,
                 resolution: int = 14, window_resolution: int = 7,
                 sr_ratio: int = 1):
        super().__init__()
        self.dim = dim
        self.resolution = resolution
        assert window_resolution > 0, 'window_resolution must be > 0'
        self.window_resolution = window_resolution

        win_res = min(window_resolution, resolution)
        self.attn = ESHA(dim, key_dim, attn_ratio,
                         resolution=win_res, sr_ratio=sr_ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H = W = self.resolution
        B, C, H_, W_ = x.shape
        assert H == H_ and W == W_, \
            f'input size mismatch: expected {(H, W)}, got {(H_, W_)}'

        if H <= self.window_resolution and W <= self.window_resolution:
            return self.attn(x)

        # Window partition: BCHW → (B*nH*nW) C h w
        x = x.permute(0, 2, 3, 1)
        pad_b = (self.window_resolution - H % self.window_resolution) % self.window_resolution
        pad_r = (self.window_resolution - W % self.window_resolution) % self.window_resolution
        if pad_b > 0 or pad_r > 0:
            x = torch.nn.functional.pad(x, (0, 0, 0, pad_r, 0, pad_b))
        pH, pW = H + pad_b, W + pad_r
        nH = pH // self.window_resolution
        nW = pW // self.window_resolution
        x = (x.view(B, nH, self.window_resolution, nW, self.window_resolution, C)
              .transpose(2, 3)
              .reshape(B * nH * nW, self.window_resolution, self.window_resolution, C)
              .permute(0, 3, 1, 2))

        x = self.attn(x)

        # Window reverse: (B*nH*nW) C h w → BCHW
        x = (x.permute(0, 2, 3, 1)
              .view(B, nH, nW, self.window_resolution, self.window_resolution, C)
              .transpose(2, 3)
              .reshape(B, pH, pW, C))
        if pad_b > 0 or pad_r > 0:
            x = x[:, :H, :W].contiguous()
        return x.permute(0, 3, 1, 2)


class CascadedViTBlock_ESHA(torch.nn.Module):
    """CascadedViT building block with ESHA as the token mixer.

    Structure (identical to CascadedViTBlock except ESHA replaces CGA):
        dw0 → CFFN → LocalESHAAttention → dw1 → CFFN

    Args:
        ed (int): Embedding dimension (input channels).
        kd (int): Key dimension for ESHA.
        ar (float): attn_ratio, controls v_dim = int(ar * kd).
        resolution (int): Input spatial resolution.
        window_resolution (int): Window size for local ESHA.
        sr_ratio (int): Spatial reduction inside ESHA (default 1 = no reduction).
    """

    def __init__(self, ed: int, kd: int, ar: float = 1.0,
                 resolution: int = 14, window_resolution: int = 7,
                 sr_ratio: int = 1):
        super().__init__()
        self.dw0 = Residual(Conv2d_BN(
            ed, ed, 3, 1, 1, groups=ed, bn_weight_init=0., resolution=resolution))
        self.ffn0 = Residual(CFFN(ed, int(ed * 2.5), resolution))
        self.mixer = Residual(LocalESHAAttention(
            ed, kd, ar, resolution=resolution,
            window_resolution=window_resolution, sr_ratio=sr_ratio))
        self.dw1 = Residual(Conv2d_BN(
            ed, ed, 3, 1, 1, groups=ed, bn_weight_init=0., resolution=resolution))
        self.ffn1 = Residual(CFFN(ed, int(ed * 2.5), resolution))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ffn1(self.dw1(self.mixer(self.ffn0(self.dw0(x)))))


class CascadedViT_ESHA(torch.nn.Module):
    """CascadedViT with ESHA replacing CascadedGroupAttention.

    Drop-in variant of CascadedViT: same overall architecture and hyper-
    parameters, but the token mixer inside each attention block is ESHA
    (single-head, 3x3 group-conv QKV, unaltered-U bypass) instead of CGA.

    The `kernels` parameter of the original model is not needed and is omitted.
    """

    def __init__(self,
                 img_size: int = 224,
                 patch_size: int = 16,
                 in_chans: int = 3,
                 num_classes: int = 1000,
                 stages=('s', 's', 's'),
                 embed_dim=(64, 128, 192),
                 key_dim=(16, 16, 16),
                 depth=(1, 2, 3),
                 num_heads=(4, 4, 4),
                 window_size=(7, 7, 7),
                 sr_ratio: int = 1,
                 down_ops=None,
                 distillation: bool = False):
        super().__init__()

        if down_ops is None:
            down_ops = [['subsample', 2], ['subsample', 2], ['']]

        resolution = img_size
        # Patch embedding (4x stride, same as baseline)
        self.patch_embed = torch.nn.Sequential(
            Conv2d_BN(in_chans, embed_dim[0] // 8, 3, 2, 1, resolution=resolution),
            torch.nn.ReLU(),
            Conv2d_BN(embed_dim[0] // 8, embed_dim[0] // 4, 3, 2, 1, resolution=resolution // 2),
            torch.nn.ReLU(),
            Conv2d_BN(embed_dim[0] // 4, embed_dim[0] // 2, 3, 2, 1, resolution=resolution // 4),
            torch.nn.ReLU(),
            Conv2d_BN(embed_dim[0] // 2, embed_dim[0], 3, 2, 1, resolution=resolution // 8),
        )

        resolution = img_size // patch_size
        # attn_ratio keeps the same value as the baseline for fair comparison
        attn_ratio = [embed_dim[i] / (key_dim[i] * num_heads[i])
                      for i in range(len(embed_dim))]

        self.blocks1 = []
        self.blocks2 = []
        self.blocks3 = []

        for i, (stg, ed, kd, dpth, ar, wd, do) in enumerate(
                zip(stages, embed_dim, key_dim, depth,
                    attn_ratio, window_size, down_ops)):
            for _ in range(dpth):
                eval('self.blocks' + str(i + 1)).append(
                    CascadedViTBlock_ESHA(ed, kd, ar, resolution, wd, sr_ratio))
            if do[0] == 'subsample':
                blk = eval('self.blocks' + str(i + 2))
                resolution_ = (resolution - 1) // do[1] + 1
                blk.append(torch.nn.Sequential(
                    Residual(Conv2d_BN(embed_dim[i], embed_dim[i], 3, 1, 1,
                                      groups=embed_dim[i], resolution=resolution)),
                    Residual(FFN(embed_dim[i], int(embed_dim[i] * 2), resolution)),
                ))
                blk.append(PatchMerging(*embed_dim[i:i + 2], resolution))
                resolution = resolution_
                blk.append(torch.nn.Sequential(
                    Residual(Conv2d_BN(embed_dim[i + 1], embed_dim[i + 1], 3, 1, 1,
                                      groups=embed_dim[i + 1], resolution=resolution)),
                    Residual(FFN(embed_dim[i + 1], int(embed_dim[i + 1] * 2), resolution)),
                ))

        self.blocks1 = torch.nn.Sequential(*self.blocks1)
        self.blocks2 = torch.nn.Sequential(*self.blocks2)
        self.blocks3 = torch.nn.Sequential(*self.blocks3)

        self.head = (BN_Linear(embed_dim[-1], num_classes)
                     if num_classes > 0 else torch.nn.Identity())
        self.distillation = distillation
        if distillation:
            self.head_dist = (BN_Linear(embed_dim[-1], num_classes)
                              if num_classes > 0 else torch.nn.Identity())

    @torch.jit.ignore
    def no_weight_decay(self):
        return set()  # ESHA has no attention_biases

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        x = self.blocks1(x)
        x = self.blocks2(x)
        x = self.blocks3(x)
        x = torch.nn.functional.adaptive_avg_pool2d(x, 1).flatten(1)
        if self.distillation:
            x = self.head(x), self.head_dist(x)
            if not self.training:
                x = (x[0] + x[1]) / 2
        else:
            x = self.head(x)
        return x