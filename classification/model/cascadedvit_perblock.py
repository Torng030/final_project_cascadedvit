"""
CascadedViT — Per-block Stochastic Depth (DropPath)

DropPath granularity: one binary mask per block per sample (shared across all
5 residual branches in the block). This matches the original Stochastic Depth
paper (He et al. 2016) where an entire residual block is dropped atomically.

Contrast with cascadedvit_v3.py (per-branch): each of the 5 Residual wrappers
inside a block generates its own independent mask.

Linear schedule: block 0 → rate 0, last main block → drop_path_rate.
Transition blocks (PatchMerging pre/post) carry no DropPath.
"""

import torch
import torch.nn.functional as F

from .cascadedvit import (
    Conv2d_BN, BN_Linear, PatchMerging, FFN, CFFN,
    Residual, LocalWindowAttention,
)


class CascadedViTBlock_PerBlock(torch.nn.Module):
    """CascadedViT main block with per-block Stochastic Depth.

    One random mask is generated per forward pass and shared by all five
    residual branches (dw0, ffn0, mixer, dw1, ffn1).
    """
    def __init__(self, type: str,
                 ed: int, kd: int, nh: int = 8,
                 ar: int = 4,
                 resolution: int = 14,
                 window_resolution: int = 7,
                 kernels: list = None,
                 drop_path_rate: float = 0.0):
        super().__init__()
        if kernels is None:
            kernels = [5, 5, 5, 5]

        self.dw0 = Conv2d_BN(ed, ed, 3, 1, 1, groups=ed,
                              bn_weight_init=0., resolution=resolution)
        self.ffn0 = CFFN(ed, int(ed * 2.5), resolution)

        if type == 's':
            self.mixer = LocalWindowAttention(
                ed, kd, nh, attn_ratio=ar,
                resolution=resolution,
                window_resolution=window_resolution,
                kernels=kernels)

        self.dw1 = Conv2d_BN(ed, ed, 3, 1, 1, groups=ed,
                              bn_weight_init=0., resolution=resolution)
        self.ffn1 = CFFN(ed, int(ed * 2.5), resolution)
        self.drop_path_rate = drop_path_rate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and self.drop_path_rate > 0:
            # Single mask shared across all branches — entire block is either
            # kept or dropped for each sample.
            mask = (torch.rand(x.size(0), 1, 1, 1, device=x.device)
                    .ge_(self.drop_path_rate)
                    .div(1 - self.drop_path_rate)
                    .detach())
            x = x + self.dw0(x)   * mask
            x = x + self.ffn0(x)  * mask
            x = x + self.mixer(x) * mask
            x = x + self.dw1(x)   * mask
            x = x + self.ffn1(x)  * mask
        else:
            x = x + self.dw0(x)
            x = x + self.ffn0(x)
            x = x + self.mixer(x)
            x = x + self.dw1(x)
            x = x + self.ffn1(x)
        return x


class CascadedViT_PerBlock(torch.nn.Module):
    """CascadedViT-S with per-block Stochastic Depth.

    Args:
        drop_path_rate: max DropPath rate (linear schedule 0 → rate across main blocks).
        use_ms_head: if True, concat-pool all three stages before classifier
                     (head input dim = 64+128+192=384); if False, use only stage3 (192).
    """

    def __init__(self, img_size=224, patch_size=16, in_chans=3,
                 num_classes=1000,
                 stages=None, embed_dim=None, key_dim=None, depth=None,
                 num_heads=None, window_size=None, kernels=None,
                 down_ops=None, distillation=False,
                 drop_path_rate: float = 0.1,
                 use_ms_head: bool = False):
        super().__init__()
        if stages is None:      stages = ['s', 's', 's']
        if embed_dim is None:   embed_dim = [64, 128, 192]
        if key_dim is None:     key_dim = [16, 16, 16]
        if depth is None:       depth = [1, 2, 3]
        if num_heads is None:   num_heads = [4, 4, 4]
        if window_size is None: window_size = [7, 7, 7]
        if kernels is None:     kernels = [5, 5, 5, 5]
        if down_ops is None:    down_ops = [['subsample', 2], ['subsample', 2], ['']]

        resolution = img_size
        self.patch_embed = torch.nn.Sequential(
            Conv2d_BN(in_chans, embed_dim[0] // 8, 3, 2, 1, resolution=resolution), torch.nn.ReLU(),
            Conv2d_BN(embed_dim[0] // 8, embed_dim[0] // 4, 3, 2, 1, resolution=resolution // 2), torch.nn.ReLU(),
            Conv2d_BN(embed_dim[0] // 4, embed_dim[0] // 2, 3, 2, 1, resolution=resolution // 4), torch.nn.ReLU(),
            Conv2d_BN(embed_dim[0] // 2, embed_dim[0], 3, 2, 1, resolution=resolution // 8),
        )

        resolution = img_size // patch_size
        attn_ratio = [embed_dim[i] / (key_dim[i] * num_heads[i]) for i in range(len(embed_dim))]

        # Linear schedule: 0 → drop_path_rate across all main blocks
        total_main = sum(depth)
        dp_rates = [drop_path_rate * i / max(total_main - 1, 1)
                    for i in range(total_main)]
        block_idx = 0

        self.blocks1 = []
        self.blocks2 = []
        self.blocks3 = []

        for i, (stg, ed, kd, dpth, nh, ar, wd, do) in enumerate(
                zip(stages, embed_dim, key_dim, depth, num_heads,
                    attn_ratio, window_size, down_ops)):
            for _ in range(dpth):
                eval('self.blocks' + str(i + 1)).append(
                    CascadedViTBlock_PerBlock(
                        stg, ed, kd, nh, ar, resolution, wd, kernels,
                        drop_path_rate=dp_rates[block_idx]))
                block_idx += 1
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

        self.use_ms_head = use_ms_head
        head_dim = sum(embed_dim) if use_ms_head else embed_dim[-1]
        self.head = BN_Linear(head_dim, num_classes) if num_classes > 0 else torch.nn.Identity()
        self.distillation = distillation
        if distillation:
            self.head_dist = BN_Linear(head_dim, num_classes) if num_classes > 0 else torch.nn.Identity()

    @torch.jit.ignore
    def no_weight_decay(self):
        return {x for x in self.state_dict().keys() if 'attention_biases' in x}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        f1 = self.blocks1(x)
        f2 = self.blocks2(f1)
        f3 = self.blocks3(f2)

        if self.use_ms_head:
            p1 = F.adaptive_avg_pool2d(f1, 1).flatten(1)
            p2 = F.adaptive_avg_pool2d(f2, 1).flatten(1)
            p3 = F.adaptive_avg_pool2d(f3, 1).flatten(1)
            feat = torch.cat([p1, p2, p3], dim=1)
        else:
            feat = F.adaptive_avg_pool2d(f3, 1).flatten(1)

        if self.distillation:
            out = self.head(feat), self.head_dist(feat)
            if not self.training:
                out = (out[0] + out[1]) / 2
        else:
            out = self.head(feat)
        return out
