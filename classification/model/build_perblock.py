"""
timm registration for CascadedViT-S with per-block Stochastic Depth.

  CascadedViT_S_DropPath_PerBlock       : per-block DropPath (rate=0.1), no MSHead
  CascadedViT_S_DropPath_PerBlock_MSHead: per-block DropPath (rate=0.1) + Multi-scale Head
  CascadedViT_S_MSHead_Only             : MSHead only, no DropPath (rate=0.0)
"""
from timm.models.registry import register_model
from .cascadedvit_perblock import CascadedViT_PerBlock

_cfg_S = {
    'img_size': 224,
    'patch_size': 16,
    'embed_dim': [64, 128, 192],
    'depth': [1, 2, 3],
    'num_heads': [4, 4, 4],
    'window_size': [7, 7, 7],
    'kernels': [5, 5, 5, 5],
}


@register_model
def CascadedViT_S_DropPath_PerBlock(num_classes=1000, pretrained=False,
                                     distillation=False, fuse=False,
                                     pretrained_cfg=None,
                                     pretrained_cfg_overlay=None,
                                     model_cfg=None,
                                     drop_path_rate=0.1):
    """Per-block Stochastic Depth only — standard single-stage head."""
    if model_cfg is None:
        model_cfg = _cfg_S
    return CascadedViT_PerBlock(
        num_classes=num_classes,
        distillation=distillation,
        drop_path_rate=drop_path_rate,
        use_ms_head=False,
        **model_cfg,
    )


@register_model
def CascadedViT_S_DropPath_PerBlock_MSHead(num_classes=1000, pretrained=False,
                                            distillation=False, fuse=False,
                                            pretrained_cfg=None,
                                            pretrained_cfg_overlay=None,
                                            model_cfg=None,
                                            drop_path_rate=0.1):
    """Per-block Stochastic Depth (rate=0.1) + Multi-scale Head (384-dim input)."""
    if model_cfg is None:
        model_cfg = _cfg_S
    return CascadedViT_PerBlock(
        num_classes=num_classes,
        distillation=distillation,
        drop_path_rate=drop_path_rate,
        use_ms_head=True,
        **model_cfg,
    )


@register_model
def CascadedViT_S_MSHead_Only(num_classes=1000, pretrained=False,
                               distillation=False, fuse=False,
                               pretrained_cfg=None,
                               pretrained_cfg_overlay=None,
                               model_cfg=None):
    """MSHead only — DropPath disabled (rate=0.0). Isolates multi-scale head contribution."""
    if model_cfg is None:
        model_cfg = _cfg_S
    return CascadedViT_PerBlock(
        num_classes=num_classes,
        distillation=distillation,
        drop_path_rate=0.0,
        use_ms_head=True,
        **model_cfg,
    )
