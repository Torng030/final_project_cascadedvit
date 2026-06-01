"""
Build the CascadedViT-ESHA model family.
ESHA replaces CascadedGroupAttention; CFFN is unchanged.
"""
import torch
from .cascadedvit_esha import CascadedViT_ESHA
from timm.models.registry import register_model


# Same hyper-parameters as baseline CascadedViT_S (kernels dropped — not used by ESHA)
_CascadedViT_S_ESHA = {
    'img_size': 224,
    'patch_size': 16,
    'embed_dim': [64, 128, 192],
    'depth': [1, 2, 3],
    'num_heads': [4, 4, 4],
    'window_size': [7, 7, 7],
    'sr_ratio': 1,
}

_CascadedViT_M_ESHA = {
    'img_size': 224,
    'patch_size': 16,
    'embed_dim': [128, 192, 224],
    'depth': [1, 2, 3],
    'num_heads': [4, 3, 2],
    'window_size': [7, 7, 7],
    'sr_ratio': 1,
}

_CascadedViT_L_ESHA = {
    'img_size': 224,
    'patch_size': 16,
    'embed_dim': [128, 256, 384],
    'depth': [1, 2, 3],
    'num_heads': [4, 4, 4],
    'window_size': [7, 7, 7],
    'sr_ratio': 1,
}


@register_model
def CascadedViT_S_ESHA(num_classes=1000, pretrained=False, distillation=False,
                        fuse=False, pretrained_cfg=None, pretrained_cfg_overlay=None,
                        model_cfg=_CascadedViT_S_ESHA):
    model = CascadedViT_ESHA(num_classes=num_classes, distillation=distillation, **model_cfg)
    if fuse:
        replace_batchnorm(model)
    return model


@register_model
def CascadedViT_M_ESHA(num_classes=1000, pretrained=False, distillation=False,
                        fuse=False, pretrained_cfg=None, pretrained_cfg_overlay=None,
                        model_cfg=_CascadedViT_M_ESHA):
    model = CascadedViT_ESHA(num_classes=num_classes, distillation=distillation, **model_cfg)
    if fuse:
        replace_batchnorm(model)
    return model


@register_model
def CascadedViT_L_ESHA(num_classes=1000, pretrained=False, distillation=False,
                        fuse=False, pretrained_cfg=None, pretrained_cfg_overlay=None,
                        model_cfg=_CascadedViT_L_ESHA):
    model = CascadedViT_ESHA(num_classes=num_classes, distillation=distillation, **model_cfg)
    if fuse:
        replace_batchnorm(model)
    return model


def replace_batchnorm(net):
    for child_name, child in net.named_children():
        if hasattr(child, 'fuse'):
            setattr(net, child_name, child.fuse())
        elif isinstance(child, torch.nn.BatchNorm2d):
            setattr(net, child_name, torch.nn.Identity())
        else:
            replace_batchnorm(child)