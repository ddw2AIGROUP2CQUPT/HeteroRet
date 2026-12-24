#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Use this model code during testing (inference stage)
"""Vision Transformer backbone with SuperGlobal GEM integration."""
import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter
import timm
from core.config import cfg

# ===== SuperGlobal GEM模块 =====
class RGEM(nn.Module):
    """Regional Maximum Activation of Convolutions with GeMPooling"""
    def __init__(self, pr=2.5, size=5):
        super(RGEM, self).__init__()
        self.pr = pr
        self.size = size
        self.lppool = nn.LPPool2d(self.pr, int(self.size), stride=1)
        self.pad = nn.ReflectionPad2d(int((self.size-1)//2.))
    
    def forward(self, x):
        nominater = (self.size**2) **(1./self.pr)
        x = 0.5*self.lppool(self.pad(x/nominater)) + 0.5*x
        return x

class SGEM(nn.Module):
    """Multi-Scale Spatial Generalized Mean Pooling"""
    def __init__(self, ps=10., infinity=True):
        super(SGEM, self).__init__()
        self.ps = ps
        self.infinity = infinity
    
    def forward(self, x):
        if isinstance(x, list) and len(x) > 1:
            x = torch.stack(x, 0)
            if self.infinity:
                x = F.normalize(x, p=2, dim=-1)
                x = torch.max(x, 0)[0]
            else:
                gamma = x.min()
                x = (x - gamma).pow(self.ps).mean(0).pow(1./self.ps) + gamma
            return x
        else:
            return x[0] if isinstance(x, list) else x

class GEMP(nn.Module):
    """Generalized Mean Pooling with learnable parameter"""
    def __init__(self, p=3.0, eps=1e-6):
        super(GEMP, self).__init__()
        self.p = Parameter(torch.ones(1) * p)
        self.eps = eps
    
    def forward(self, x):
        # x: [B, C, H, W] -> [B, C]
        return F.adaptive_avg_pool2d(x.clamp(min=self.eps).pow(self.p), (1, 1)).pow(1./self.p).flatten(1)

# ===== 增强的GlobalHead =====
class EnhancedGlobalHead(nn.Module):
    """带SuperGlobal GEM增强的全局头部"""
    def __init__(self, w_in, nc, use_rgem=True, use_gemp=True):
        super(EnhancedGlobalHead, self).__init__()
        self.use_rgem = use_rgem
        self.use_gemp = use_gemp
        
        # GEM模块
        if use_rgem:
            self.rgem = RGEM(pr=3.0, size=5)
        if use_gemp:
            self.gemp = GEMP(p=3.0)
        else:
            self.gem = nn.AdaptiveAvgPool2d((1, 1))
        
        # 分类头
        self.fc = nn.Linear(w_in, nc)
        
        # 权重初始化
        self._init_weights()
    
    def _init_weights(self):
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.constant_(self.fc.bias, 0)
    
    def forward(self, x):
        # 应用RGEM
        if self.use_rgem:
            x = self.rgem(x)
        
        # 应用GEMP或普通池化
        if self.use_gemp:
            x = self.gemp(x)
        else:
            x = self.gem(x).flatten(1)
        
        # L2归一化
        x = F.normalize(x, p=2, dim=1)
        
        return x

class ViTBackbone(nn.Module):
    """ViT backbone with SuperGlobal GEM integration"""
    def __init__(self):
        super(ViTBackbone, self).__init__()
        model_name = cfg.VIT.MODEL_NAME
        pretrained = bool(cfg.VIT.PRETRAINED)
        
        self.vit = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        self.embed_dim = getattr(self.vit, "embed_dim", None)
        if self.embed_dim is None:
            self.embed_dim = getattr(self.vit, "num_features", None)
        if self.embed_dim is None:
            raise RuntimeError("无法获取embed_dim")
        
        # 🔥 卷积适配器：ViT -> ResNet格式
        self.feature_adapter = nn.Sequential(
            nn.Conv2d(self.embed_dim, 2048, kernel_size=1, bias=False),
            nn.BatchNorm2d(2048),
            nn.ReLU(inplace=True)
        )
        
        # 🔥 局部特征分支：2048 -> 1024
        self.local_adapter = nn.Sequential(
            nn.Conv2d(2048, 1024, kernel_size=1, bias=False),
            nn.BatchNorm2d(1024),
            nn.ReLU(inplace=True)
        )
        
        # 🔥 使用增强的全局头部（集成GEM）
        gem_config = getattr(cfg.MODEL, 'GEM', None)
        if gem_config:
            use_rgem = getattr(gem_config, 'USE_RGEM', True)
            use_gemp = getattr(gem_config, 'USE_GEMP', True)
        else:
            use_rgem = True
            use_gemp = True
        
        self.head = EnhancedGlobalHead(2048, cfg.MODEL.HEADS.REDUCTION_DIM, use_rgem, use_gemp)
        self.patch_size = self._get_patch_size()
        
        # 🔥 多尺度支持（可选）
        self.sgem = SGEM() if getattr(gem_config, 'USE_SGEM', False) else None
    
    def _get_patch_size(self):
        if hasattr(self.vit, "patch_embed") and hasattr(self.vit.patch_embed, "patch_size"):
            p = self.vit.patch_embed.patch_size
            return p[0] if isinstance(p, tuple) else int(p)
        return 16
    
    def forward(self, x, scales=None):
        B, C, H, W = x.shape
        
        # 多尺度处理
        if scales is not None and self.sgem is not None and self.training:
            feature_list = []
            for scale in scales:
                if scale != 1.0:
                    scaled_x = F.interpolate(x, scale_factor=scale, mode='bilinear', align_corners=False)
                    scaled_x = F.interpolate(scaled_x, size=(H, W), mode='bilinear', align_corners=False)
                else:
                    scaled_x = x
                
                features = self._forward_single(scaled_x)
                feature_list.append(features[0])  # 只取全局特征
            
            # SGEM融合多尺度特征
            global_feature = self.sgem(feature_list)
            _, local_features = self._forward_single(x)  # 局部特征使用原始尺度
            return global_feature, local_features
        else:
            return self._forward_single(x)
    
    def _forward_single(self, x):
        """单尺度前向传播"""
        B, C, H, W = x.shape
        features = self.vit.forward_features(x)  # [B, N+1, embed_dim]
        
        # 只使用patch tokens
        patch_tokens = features[:, 1:]  # [B, N, embed_dim]
        
        # 重塑为空间特征图
        N = patch_tokens.shape[1]
        H_p = W_p = int(math.sqrt(N))
        patch_feature_map = patch_tokens.transpose(1, 2).reshape(B, self.embed_dim, H_p, W_p)
        
        # # 下采样到 7x7
        # patch_feature_map = F.adaptive_avg_pool2d(patch_feature_map, (7, 7))
        
        # 通过卷积转换到ResNet维度
        global_features = self.feature_adapter(patch_feature_map)  # [B, 2048, 7, 7]
        local_features = self.local_adapter(global_features)       # [B, 1024, 7, 7]
        
        # 🔥 使用增强的头部（包含GEM）
        global_feature = self.head(global_features)  # [B, reduction_dim]
        
        return global_feature, local_features

# 保持其他类不变...
class ViTAttentionHead(nn.Module):
    def __init__(self, w_in, nc):
        super(ViTAttentionHead, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(w_in, nc, bias=True)
        nn.init.normal_(self.fc.weight, 0, 0.01)
        nn.init.constant_(self.fc.bias, 0)
    
    def forward(self, x):
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

class ViTLocalAttention(nn.Module):
    def __init__(self, embed_dim, num_classes):
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim)
        
        self.spatial_attention = nn.Sequential(
            nn.Linear(embed_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 1)
        )
        
        self.feature_proj = nn.Sequential(
            nn.Linear(embed_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(512, 512)
        )
        
        self.classifier = nn.Linear(512, num_classes, bias=True)
        self._epoch = 1
        
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        
    def set_epoch(self, epoch):
        self._epoch = epoch
        
    def forward(self, patch_tokens, targets=None):
        patch_tokens = self.norm(patch_tokens)
        
        attention_weights = self.spatial_attention(patch_tokens)
        attention_weights = F.softmax(attention_weights.squeeze(-1), dim=1)
        
        attended_feature = torch.sum(
            patch_tokens * attention_weights.unsqueeze(-1), 
            dim=1
        )
        
        global_feature = patch_tokens.mean(dim=1)
        
        if self.training:
            weight = min(0.8, self._epoch / 50.0)
        else:
            weight = 0.7
            
        local_feature = weight * attended_feature + (1 - weight) * global_feature
        local_feature = self.feature_proj(local_feature)
        local_feature = F.normalize(local_feature, p=2, dim=1)
        
        normalized_weight = F.normalize(self.classifier.weight, p=2, dim=1)
        logits = F.linear(local_feature, normalized_weight, self.classifier.bias)
        
        if self.training:
            scale = 12.0 if self._epoch < 30 else 15.0
        else:
            scale = 18.0
        logits = logits * scale
        
        return logits